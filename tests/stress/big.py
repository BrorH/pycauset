"""Multi-GB steps for `tests.stress.sequences --big`: results of gigabytes on a volume that fills.

The round-1 and round-2 sequences check every value against NumPy mirrors, which caps their
operands at tens of MB. Here an object's values are a formula of its indices, f(I, J), so the
oracle costs nothing per byte: an input is written from its formula (a .npy on the volume, then
`load_npy` or `pc.matrix(..., storage="disk")`), every operation composes the formulas as NumPy
would compute them, and a check evaluates a few rows, columns and corner windows of the result
against the formula. The objects are as large as `--n` makes them (n = 20,000 float64: 3.2 GB),
so a few live objects, their saves and the engine's temporaries fill a volume a few GB larger:
the steps meet disk refusals and, with `--kill-after`, die mid-write, and the parent compares
the volume's used space with its visible files after every step and after the exit.

Inputs are small exact values (a * i + b * j + c, halves for floats), so sums and products stay
exact in float64 and integers do not overflow; integer results are compared by value (PyCauset
widens where NumPy wraps)."""

from __future__ import annotations

import os
import random
import time

import numpy as np
import pycauset as pc

MAX_SLOTS = 4
ROWS = 4  # rows, columns and windows a check exports
DT = {"float64": np.float64, "float32": np.float32, "int32": np.int32, "int64": np.int64}


class Wrong(Exception):
    pass


class Skip(Exception):
    pass


class Slot:
    def __init__(self, obj, f, shape, hist, origin, paths=()):
        self.obj, self.f, self.shape, self.hist, self.origin = obj, f, tuple(shape), hist, origin
        self.paths = list(paths)  # files on the volume that only this slot keeps
        self.dtype = str(obj.dtype)

    def drop_mirror(self):  # the name the child's loop calls; here: the slot's own files
        self.obj = None
        for p in self.paths:
            try:
                os.unlink(p)
            except OSError:
                pass  # Windows: still mapped by another object loaded from it
        self.paths = []


def is_int(dt: str) -> bool:
    return dt.startswith("int") or dt.startswith("uint") or dt == "bool"


def tolerance(dt: str, scale: float) -> float:
    if "float32" in dt or "float16" in dt:
        return 2e-6 * max(1.0, scale)
    if is_int(dt):
        return 0.0
    return 1e-13 * max(1.0, scale)


def to_np(x):
    return x if isinstance(x, np.ndarray) else np.asarray(pc.to_numpy(x) if hasattr(pc, "to_numpy") else x)


def grid(rows, cols):
    return np.asarray(rows, np.int64)[:, None], np.asarray(cols, np.int64)[None, :]


class BigSequence:
    """Steps over formula-valued objects. Step k draws from Random((seed, k)), as Sequence."""

    def __init__(self, seed: int, n: int, files: str):
        self.seed, self.n, self.files = seed, n, files
        self.slots: list[Slot] = []
        self.counts: dict[str, int] = {}
        self.saves = files

    # -- the oracle --
    def check(self, obj, f, shape, what, rng, dtype=None, scale=1.0):
        got_shape = tuple(obj.shape)
        if got_shape != tuple(shape):
            raise Wrong(f"{what}: shape {got_shape}, expected {tuple(shape)}")
        dt = dtype or str(obj.dtype)
        R, C = shape
        pieces = []
        for _ in range(ROWS):
            i = rng.randrange(R)
            pieces.append(((i, i + 1), (0, C)))
            j = rng.randrange(C)
            pieces.append(((0, R), (j, j + 1)))
        h, w = min(R, 64), min(C, 64)
        pieces += [((0, h), (0, w)), ((R - h, R), (C - w, C)), ((R - h, R), (0, w))]
        for (i0, i1), (j0, j1) in pieces:
            g = to_np(obj[i0:i1, j0:j1])
            ref = f(*grid(range(i0, i1), range(j0, j1)))
            ref = np.broadcast_to(ref, (i1 - i0, j1 - j0))
            self.compare(g, ref, f"{what} [{i0}:{i1}, {j0}:{j1}]", dt, scale)

    def compare(self, g, ref, what, dt, scale=1.0):
        g = np.asarray(g)
        ref = np.asarray(ref)
        if g.shape != ref.shape:
            raise Wrong(f"{what}: shape {g.shape}, expected {ref.shape}")
        gf, rf = g.astype(np.float64), ref.astype(np.float64)
        tol = tolerance(dt, scale) * max(1.0, float(np.max(np.abs(rf))) if rf.size else 1.0)
        bad = ~((np.abs(gf - rf) <= tol) | (np.isnan(gf) & np.isnan(rf)))
        if bad.any():
            idx = [tuple(int(v) for v in t) for t in np.argwhere(bad)[:3]]
            raise Wrong(f"{what}: {int(bad.sum())} of {bad.size} differ, first {[(t, gf[t], rf[t]) for t in idx]}")

    def row_sums(self, f, rows, C):
        out = np.zeros(len(rows))
        for j0 in range(0, C, 1 << 16):
            out += f(*grid(rows, range(j0, min(C, j0 + (1 << 16))))).sum(axis=1)
        return out

    # -- slots --
    def add(self, k, obj, f, shape, hist, paths=()):
        while len(self.slots) >= MAX_SLOTS:
            self.slots.pop(0).drop_mirror()
        s = Slot(obj, f, shape, hist, k, paths)
        self.slots.append(s)
        return s

    def pick(self, rng, pred=lambda s: True):
        c = [s for s in self.slots if s.obj is not None and pred(s)]
        if not c:
            raise Skip("no operand")
        return rng.choice(c)

    def numeric(self, s):
        return s.dtype != "bool"

    def step(self, k: int) -> str:
        rng = random.Random(self.seed * 1_000_003 + k)
        kinds = ["new", "new", "view", "binop", "binop", "scalar", "astype", "copyT", "saveload",
                 "saveload", "inplace", "out", "matvec", "reduce", "lazy", "lazy", "thin", "clip",
                 "where", "write", "gather", "drop"]
        kind = "new" if len(self.slots) < 2 else rng.choice(kinds)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return getattr(self, "do_" + kind)(k, rng)

    def verify_all(self, k):
        rng = random.Random(self.seed * 7 + k)
        for s in self.slots:
            self.check(s.obj, s.f, s.shape, f"live {s.hist} (step {s.origin}) after step {k}", rng, scale=s.shape[1])

    # -- steps --
    def do_new(self, k, rng):
        dt = rng.choice(["float64", "float64", "float32", "int32", "int64"])
        n = self.n
        m = rng.choice([n, n, n - rng.randrange(1, 300)])
        a, b = rng.choice([-1, 1, 2]), rng.choice([-1, 1, 2])
        c = rng.randrange(-3, 4)
        sym = rng.random() < 0.15 and m == n
        if sym:
            b = a
        q = 1 if is_int(dt) else 0.5  # halves: exact in every float type
        f0 = lambda I, J, a=a, b=b, c=c, q=q: ((a * I + b * J + c) * q)
        path = os.path.join(self.files, f"in{k}.npy")
        # Written with write(), not a writable memmap: on a full volume NumPy's mapped store is a
        # SIGBUS (the driver's, not the engine's); write() says ENOSPC.
        itemsize = np.dtype(DT[dt]).itemsize
        step = max(1, (16 << 20) // (m * itemsize))
        try:
            with open(path, "wb") as fh:
                np.lib.format.write_array_header_1_0(
                    fh, {"descr": np.lib.format.dtype_to_descr(np.dtype(DT[dt])), "fortran_order": False,
                         "shape": (n, m)})
                for i in range(0, n, step):
                    fh.write(f0(*grid(range(i, min(n, i + step)), range(m))).astype(DT[dt]).tobytes())
        except OSError as e:
            os.unlink(path)
            raise Skip(f"the input does not fit on the volume ({e.strerror})")
        how = rng.choice(["load_npy", "load_npy_r", "matrix_disk", "triu", "sym"] if sym else
                         ["load_npy", "load_npy", "load_npy_r", "matrix_disk", "triu"])
        paths = [path]
        if how == "load_npy":
            obj = pc.load_npy(path)
            f = f0
        elif how == "load_npy_r":
            obj = pc.load_npy(path, mmap_mode=None)
            f = f0
        elif how == "matrix_disk":
            obj = pc.matrix(np.load(path, mmap_mode="r"), storage="disk")
            os.unlink(path)  # copied: the engine's file is the object
            paths = []
            f = f0
        elif how == "triu":
            if m != n:
                raise Skip("triu of a rectangle")
            obj = pc.triu(pc.load_npy(path))
            f = lambda I, J, f0=f0: np.where(J >= I, f0(I, J), 0)
        else:
            obj = pc.symmetric(pc.load_npy(path))
            f = f0
        self.check(obj, f, (n, m), f"new {how} {dt}", rng)
        self.add(k, obj, f, (n, m), f"{how}/{dt}/{n}x{m}", paths)
        return f"new {how} {dt} {n}x{m}"

    def do_view(self, k, rng):
        s = self.pick(rng)
        R, C = s.shape
        if rng.random() < 0.5:
            obj, f, shape, v = s.obj.T, (lambda I, J, g=s.f: g(J, I)), (C, R), "T"
        else:
            i0, j0 = rng.randrange(R // 2), rng.randrange(C // 2)
            i1, j1 = rng.randrange(i0 + R // 4, R + 1), rng.randrange(j0 + C // 4, C + 1)
            obj = s.obj[i0:i1, j0:j1]
            f, shape, v = (lambda I, J, g=s.f, i0=i0, j0=j0: g(I + i0, J + j0)), (i1 - i0, j1 - j0), "win"
        self.check(obj, f, shape, f"view {v} of {s.hist}", rng)
        self.add(k, obj, f, shape, f"{v}({s.hist})")
        return f"view {v} {s.dtype}"

    def do_binop(self, k, rng):
        a = self.pick(rng, self.numeric)
        b = self.pick(rng, lambda s: s.shape == a.shape and self.numeric(s))
        op = rng.choice(["+", "-", "*", "maximum", "<"])
        if op == "*" and is_int(a.dtype) and is_int(b.dtype):
            op = "+"
        fa, fb = a.f, b.f
        if op == "maximum":
            obj, f = pc.maximum(a.obj, b.obj), (lambda I, J: np.maximum(fa(I, J), fb(I, J)))
        else:
            obj = eval(f"A {op} B", {"A": a.obj, "B": b.obj})
            f = lambda I, J: eval(f"p {op} q", {"p": fa(I, J), "q": fb(I, J)})
        self.check(obj, f, a.shape, f"{a.hist} {op} {b.hist}", rng)
        if rng.random() < 0.5:
            self.add(k, obj, f, a.shape, f"({a.hist}{op}{b.hist})")
        return f"binop {op} {a.dtype} {b.dtype}"

    def do_scalar(self, k, rng):
        a = self.pick(rng, self.numeric)
        op, c = rng.choice([("+", 2), ("*", 3), ("-", 1.5), ("/", 2), ("*", 0.5)])
        obj = eval(f"A {op} c", {"A": a.obj, "c": c})
        fa = a.f
        f = lambda I, J: eval(f"p {op} c", {"p": fa(I, J), "c": c})
        self.check(obj, f, a.shape, f"{a.hist} {op} {c}", rng)
        if rng.random() < 0.4:
            self.add(k, obj, f, a.shape, f"({a.hist}{op}{c})")
        return f"scalar {op} {a.dtype}"

    def do_astype(self, k, rng):
        a = self.pick(rng, self.numeric)
        t = rng.choice(["float64", "float32", "int64"])
        if t == "int64" and not is_int(a.dtype):
            t = "float64"
        obj = a.obj.astype(t)
        self.check(obj, a.f, a.shape, f"{a.hist}.astype({t})", rng)
        if rng.random() < 0.5:
            self.add(k, obj, a.f, a.shape, f"{t}({a.hist})")
        return f"astype {a.dtype}->{t}"

    def do_copyT(self, k, rng):
        a = self.pick(rng)
        obj = a.obj.T.copy()
        f = lambda I, J, g=a.f: g(J, I)
        shape = a.shape[::-1]
        self.check(obj, f, shape, f"{a.hist}.T.copy()", rng)
        kind = type(a.obj).__name__
        self.add(k, obj, f, shape, f"Tcopy({a.hist})")
        return f"copyT {a.dtype} {kind}"

    def do_saveload(self, k, rng):
        a = self.pick(rng)
        how = rng.choice(["pyc", "pyc", "npy", "npy_r"])
        if how == "pyc":
            path = os.path.join(self.saves, f"f{k}.pyc")
            pc.save(a.obj, path)
            obj = pc.load(path)
        else:
            path = os.path.join(self.saves, f"f{k}.npy")
            pc.save_npy(a.obj, path)
            obj = pc.load_npy(path, mmap_mode=None) if how == "npy_r" else pc.load_npy(path)
        self.check(obj, a.f, a.shape, f"load(save {how}({a.hist}))", rng)
        kind = type(a.obj).__name__
        self.add(k, obj, a.f, a.shape, f"load({a.hist})", [path])
        return f"saveload {how} {a.dtype} {kind}"

    def do_inplace(self, k, rng):
        a = self.pick(rng, lambda s: type(s.obj).__name__ == "DenseMatrix" and self.numeric(s))
        use_b = rng.random() < 0.5
        op = rng.choice(["+=", "-="] + (["*="] if not is_int(a.dtype) or not use_b else []))
        if use_b:
            b = self.pick(rng, lambda s: s.shape == a.shape and self.numeric(s) and s is not a
                          and (not is_int(a.dtype) or is_int(s.dtype)))
            rhs, fr = b.obj, b.f
        else:
            rhs, fr = 2, (lambda I, J: 2)
        o = a.obj
        try:
            if op == "+=":
                o += rhs
            elif op == "-=":
                o -= rhs
            else:
                o *= rhs
        except TypeError as e:
            if "cast" in str(e):
                raise Skip("in place into another dtype")
            raise
        fa = a.f
        sym = {"+=": "+", "-=": "-", "*=": "*"}[op]
        a.obj = o
        a.f = lambda I, J: eval(f"p {sym} q", {"p": fa(I, J), "q": fr(I, J)})
        a.hist += f"|{op}{k}"
        self.check(a.obj, a.f, a.shape, f"{a.hist}", rng)
        return f"inplace {op} {a.dtype} {'obj' if use_b else 'scalar'}"

    def do_out(self, k, rng):
        c = self.pick(rng, lambda s: type(s.obj).__name__ == "DenseMatrix" and not is_int(s.dtype))
        a = self.pick(rng, lambda s: s.shape == c.shape and s is not c and self.numeric(s))
        b = self.pick(rng, lambda s: s.shape == c.shape and s is not c and self.numeric(s))
        fa, fb = a.f, b.f
        try:
            res = pc.add(a.obj, b.obj, out=c.obj)
        except TypeError as e:
            if "cast" in str(e):
                raise Skip("out= of another dtype")
            raise
        if res is not c.obj:
            raise Wrong("pc.add(out=) returned a new object")
        c.f = lambda I, J: fa(I, J) + fb(I, J)
        c.hist += f"|out{k}"
        self.check(c.obj, c.f, c.shape, f"add(out=) {c.hist}", rng, scale=2)
        return f"out add -> {c.dtype}"

    def vec(self, rng, m, cols=1):
        v = np.array([rng.choice([-1.0, 0.5, 1.0, 2.0]) for _ in range(m * cols)])
        return v if cols == 1 else v.reshape(m, cols)

    def do_matvec(self, k, rng):
        a = self.pick(rng, self.numeric)
        R, C = a.shape
        t = rng.random() < 0.4
        if t:
            v = self.vec(rng, R)
            got = to_np(a.obj.T @ pc.vector(v))
            f = lambda I, J, g=a.f: g(J, I)
            rows, n_in = sorted(rng.sample(range(C), min(C, 8))), R
        else:
            v = self.vec(rng, C)
            got = to_np(a.obj @ pc.vector(v))
            f, rows, n_in = a.f, sorted(rng.sample(range(R), min(R, 8))), C
        ref = np.zeros(len(rows))
        for j0 in range(0, n_in, 1 << 16):
            j1 = min(n_in, j0 + (1 << 16))
            ref += f(*grid(rows, range(j0, j1))) @ v[j0:j1]
        self.compare(got[rows], ref, f"{a.hist}{'.T' if t else ''} @ v", str(got.dtype), n_in)
        return f"matvec {a.dtype} T={t}"

    def do_thin(self, k, rng):
        a = self.pick(rng, self.numeric)
        R, C = a.shape
        X = self.vec(rng, C, rng.choice([4, 16]))
        obj = a.obj @ pc.matrix(X)
        rows = sorted(rng.sample(range(R), min(R, 6)))
        got = to_np(obj[rows[0]:rows[0] + 1])
        ref = np.zeros((1, X.shape[1]))
        for j0 in range(0, C, 1 << 16):
            j1 = min(C, j0 + (1 << 16))
            ref += a.f(*grid(rows[:1], range(j0, j1))) @ X[j0:j1]
        self.compare(got, ref, f"{a.hist} @ X{X.shape[1]}", str(obj.dtype), C)
        return f"thin {a.dtype} x{X.shape[1]}"

    def do_reduce(self, k, rng):
        a = self.pick(rng, self.numeric)
        R, C = a.shape
        how = rng.choice(["sum1", "sum0", "sum", "max"])
        if how == "sum1":
            got = to_np(pc.sum(a.obj, axis=1))
            rows = sorted(rng.sample(range(R), min(R, 8)))
            self.compare(got[rows], self.row_sums(a.f, rows, C), f"sum({a.hist}, axis=1)", a.dtype, C)
        elif how == "sum0":
            got = to_np(pc.sum(a.obj, axis=0))
            cols = sorted(rng.sample(range(C), min(C, 8)))
            self.compare(got[cols], self.row_sums(lambda I, J: a.f(J, I), cols, R), f"sum({a.hist}, axis=0)",
                         a.dtype, R)
        else:
            got = float(pc.sum(a.obj) if how == "sum" else pc.max(a.obj))
            acc = 0.0 if how == "sum" else -np.inf
            step = max(1, (8 << 20) // C)
            for i in range(0, R, step):
                blk = a.f(*grid(range(i, min(R, i + step)), range(C)))
                blk = np.broadcast_to(blk, (min(R, i + step) - i, C))
                acc = acc + float(blk.sum()) if how == "sum" else max(acc, float(blk.max()))
            self.compare(np.array([got]), np.array([acc]), f"{how}({a.hist})", a.dtype, R * C if how == "sum" else 1)
        return f"reduce {how} {a.dtype}"

    def do_lazy(self, k, rng):
        a = self.pick(rng, self.numeric)
        b = self.pick(rng, lambda s: s.shape == a.shape and self.numeric(s))
        R, C = a.shape
        fa, fb = a.f, b.f
        form = rng.choice(["sum_matvec", "sum_axis", "plus_T"])
        if form == "plus_T" and R != C:
            form = "sum_matvec"
        if form == "sum_matvec":
            v = self.vec(rng, C)
            got = to_np((a.obj + b.obj) @ pc.vector(v))
            rows = sorted(rng.sample(range(R), min(R, 8)))
            ref = np.zeros(len(rows))
            for j0 in range(0, C, 1 << 16):
                j1 = min(C, j0 + (1 << 16))
                I, J = grid(rows, range(j0, j1))
                ref += np.broadcast_to(fa(I, J) + fb(I, J), (len(rows), j1 - j0)) @ v[j0:j1]
            self.compare(got[rows], ref, f"({a.hist} + {b.hist}) @ v", str(got.dtype), C)
        elif form == "sum_axis":
            got = to_np(pc.sum(a.obj * 2 + b.obj, axis=1))
            rows = sorted(rng.sample(range(R), min(R, 8)))
            self.compare(got[rows], self.row_sums(lambda I, J: fa(I, J) * 2 + fb(I, J), rows, C),
                         f"sum(2 {a.hist} + {b.hist}, axis=1)", str(got.dtype), C)
        else:
            obj = a.obj + a.obj.T
            f = lambda I, J: fa(I, J) + fa(J, I)
            self.check(obj, f, a.shape, f"{a.hist} + {a.hist}.T", rng, scale=2)
            if rng.random() < 0.4:
                self.add(k, obj, f, a.shape, f"plusT({a.hist})")
        return f"lazy {form} {a.dtype}"

    def do_clip(self, k, rng):
        a = self.pick(rng, self.numeric)
        lo, hi = -100, 1000
        obj = pc.clip(a.obj, lo, hi)
        fa = a.f
        f = lambda I, J: np.clip(fa(I, J), lo, hi)
        self.check(obj, f, a.shape, f"clip({a.hist})", rng)
        if rng.random() < 0.3:
            self.add(k, obj, f, a.shape, f"clip({a.hist})")
        return f"clip {a.dtype}"

    def do_where(self, k, rng):
        a = self.pick(rng, self.numeric)
        b = self.pick(rng, lambda s: s.shape == a.shape and self.numeric(s))
        fa, fb = a.f, b.f
        obj = pc.where(a.obj > 0, a.obj, b.obj)
        f = lambda I, J: np.where(fa(I, J) > 0, fa(I, J), fb(I, J))
        self.check(obj, f, a.shape, f"where({a.hist} > 0, ., {b.hist})", rng)
        if rng.random() < 0.3:
            self.add(k, obj, f, a.shape, f"where({a.hist})")
        return f"where {a.dtype} {b.dtype}"

    def do_write(self, k, rng):
        a = self.pick(rng, lambda s: type(s.obj).__name__ == "DenseMatrix" and self.numeric(s))
        R, C = a.shape
        i0, j0 = rng.randrange(R), rng.randrange(C)
        i1 = rng.choice([i0 + 1, rng.randrange(i0 + 1, R + 1)])
        j1 = rng.choice([C, rng.randrange(j0 + 1, C + 1)])
        a.obj[i0:i1, j0:j1] = 2
        fa = a.f
        a.f = lambda I, J: np.where((I >= i0) & (I < i1) & (J >= j0) & (J < j1), 2, fa(I, J))
        a.hist += f"|w{k}"
        self.check(a.obj, a.f, a.shape, f"write [{i0}:{i1}, {j0}:{j1}] on {a.hist}", rng)
        got = to_np(a.obj[i0:i0 + 1, j0:min(j1, j0 + 64)])
        self.compare(got, np.full(got.shape, 2.0), f"written block of {a.hist}", a.dtype)
        return f"write {i1 - i0}x{j1 - j0} {a.dtype}"

    def do_gather(self, k, rng):
        a = self.pick(rng)
        R, C = a.shape
        ri = sorted(rng.sample(range(R), min(R, rng.choice([7, 300]))))
        if rng.random() < 0.5:
            rng.shuffle(ri)
        obj = a.obj[ri]
        idx = np.asarray(ri)
        f = lambda I, J, g=a.f: g(idx[I], J)
        self.check(obj, f, (len(ri), C), f"gather rows of {a.hist}", rng)
        return f"gather {len(ri)} rows {a.dtype}"

    def do_drop(self, k, rng):
        if len(self.slots) <= 1:
            raise Skip("keep one")
        s = self.pick(rng)
        self.slots.remove(s)
        s.drop_mirror()
        return f"drop {s.hist}"
