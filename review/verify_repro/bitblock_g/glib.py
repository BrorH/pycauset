import warnings
warnings.simplefilter("ignore")
import numpy as np
import pycauset as pc

INTS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
BITDT = ["bool"] + INTS
NPD = {"bool": np.bool_, "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
       "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32, "uint64": np.uint64,
       "float16": np.float16, "float32": np.float32, "float64": np.float64,
       "complex_float16": np.complex64, "complex_float32": np.complex64, "complex_float64": np.complex128}


def rand_bits(rng, shape, dt, mode=None):
    if dt == "bool":
        p = rng.choice([0.0, 0.5, 1.0, 0.1, 0.9]) if mode is None else mode
        return rng.random(shape) < p
    info = np.iinfo(NPD[dt])
    m = rng.integers(4) if mode is None else mode
    if m == 0:  # full range
        return rng.integers(info.min, info.max, size=shape, dtype=NPD[dt], endpoint=True)
    if m == 1:  # small
        lo = 0 if info.min == 0 else -5
        return rng.integers(lo, 6, size=shape).astype(NPD[dt])
    if m == 2:  # extremes
        pool = np.array([info.min, info.max, 0, 1, info.max // 2, info.min // 2 if info.min else 3], dtype=NPD[dt])
        return pool[rng.integers(len(pool), size=shape)]
    a = rng.integers(info.min, info.max, size=shape, dtype=NPD[dt], endpoint=True)
    return np.where(rng.random(shape) < 0.5, a, np.zeros_like(a))


CLASSES = ["dense", "rect", "tall", "tri", "tridiag", "causal", "sym", "anti", "diag", "ident", "identrect", "vec", "unitvec"]


def supported(cls, dt):
    if cls == "causal":
        return dt == "bool"
    if cls == "anti":
        return dt != "bool" and not dt.startswith("uint")
    return True


def make(cls, dt, n, rng):
    """(pc object, numpy array)"""
    D = NPD[dt]
    if cls == "dense":
        a = rand_bits(rng, (n, n), dt); return pc.matrix(a, dtype=dt), a
    if cls == "rect":
        a = rand_bits(rng, (n, n + 3), dt); return pc.matrix(a, dtype=dt), a
    if cls == "tall":
        a = rand_bits(rng, (n + 2, n), dt); return pc.matrix(a, dtype=dt), a
    if cls in ("tri", "tridiag"):
        hd = cls == "tridiag"
        a = np.triu(rand_bits(rng, (n, n), dt), 0 if hd else 1)
        T = pc.TriangularMatrix(n, dt, has_diagonal=hd)
        if n:
            T[:, :] = a
        return T, a
    if cls == "causal":
        a = np.triu(rng.random((n, n)) < rng.choice([0.1, 0.5, 0.95]), 1)
        return pc.causal_matrix(a), a
    if cls == "sym":
        a = rand_bits(rng, (n, n), dt); a = np.triu(a) | np.triu(a, 1).T if dt == "bool" else np.triu(a) + np.triu(a, 1).T
        return pc.symmetric(a), a
    if cls == "anti":
        info = np.iinfo(D)
        a = np.triu(rand_bits(rng, (n, n), dt), 1)
        a[a == info.min] = info.min + 1
        a = (a - a.T).astype(D)
        return pc.antisymmetric(a), a
    if cls == "diag":
        d = rand_bits(rng, (n,), dt)
        Dm = pc.DiagonalMatrix(n, dt)
        if n:
            Dm[:, :] = np.diag(d).astype(D)
        return Dm, np.diag(d).astype(D)
    if cls == "ident":
        return pc.identity(n, dtype=dt), np.eye(n, dtype=D)
    if cls == "identrect":
        return pc.IdentityMatrix(n, n + 2, dtype=dt), np.eye(n, n + 2, dtype=D)
    if cls == "vec":
        a = rand_bits(rng, (n,), dt); return pc.vector(a, dtype=dt), a
    if cls == "unitvec":
        k = int(rng.integers(n)); a = np.zeros(n, D); a[k] = 1
        return pc.UnitVector(n, k, dt), a
    raise KeyError(cls)


def views_for(a):
    if a.ndim == 1:
        return ["plain", "T", "slice", "step", "rstep"]
    return ["plain", "T", "slice", "window", "step", "step3", "rstep", "TT", "Twin", "x3", "neg", "x3T"]


def view(obj, a, v, rng=None):
    if v == "plain":
        return obj, a
    if v == "T":
        if a.ndim == 1:
            return obj.T, a[None, :]
        return obj.T, a.T
    if v == "TT":
        return obj.T.T, a
    if v == "x3":
        r = a.astype(object) * 3
        return obj * 3, r
    if v == "neg":
        if a.dtype == np.bool_:
            raise ValueError("skip")
        return -obj, -(a.astype(object))
    if v == "x3T":
        return (obj * 3).T, (a.astype(object) * 3).T
    n = a.shape[0]
    if a.ndim == 1:
        if v == "slice":
            return obj[1:n - 1], a[1:n - 1]
        if v == "step":
            return obj[::2], a[::2]
        if v == "rstep":
            return obj[::-3], a[::-3]
        raise KeyError(v)
    m = a.shape[1]
    if v == "slice":
        return obj[1:n, 0:m - 1], a[1:n, 0:m - 1]
    if v == "window":
        k = min(n, m)
        return obj[1:k - 1, 1:k - 1], a[1:k - 1, 1:k - 1]
    if v == "step":
        return obj[::2, ::2], a[::2, ::2]
    if v == "step3":
        return obj[1::3, 1::3], a[1::3, 1::3]
    if v == "rstep":
        return obj[::-2, ::-2], a[::-2, ::-2]
    if v == "Twin":
        k = min(n, m)
        return obj.T[0:k - 1, 0:k - 1], a.T[0:k - 1, 0:k - 1]
    raise KeyError(v)


def exp(o):
    return np.asarray(pc.to_numpy(o, allow_huge=True))


def same_bits(x, y):
    x = np.asarray(x); y = np.asarray(y)
    if x.shape != y.shape:
        return False
    if x.dtype.kind in "fc" or y.dtype.kind in "fc":
        if x.dtype != y.dtype:
            return False
        return np.array_equal(x.view(np.uint8), y.view(np.uint8)) if x.flags.c_contiguous and y.flags.c_contiguous else np.array_equal(np.ascontiguousarray(x).view(np.uint8), np.ascontiguousarray(y).view(np.uint8))
    return np.array_equal(x, y)


def object_to_dtype(a):
    """an object array (exact ints from x3 / neg) to the smallest NumPy dtype that holds it? keep object"""
    return a
