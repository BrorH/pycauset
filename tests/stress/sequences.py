"""Long random sequences of operations past the memory, each step timed and measured.

    python -m tests.stress.sequences run SEEDS [--steps 150] [--n 1200] [--limit 48M]
                                       [--cgroup 600M] [--step-timeout 90] [--out DIR]
    python -m tests.stress.sequences child SEED ...   # one seed in this process (what `run` starts)
    python -m tests.stress.sequences repro SEED STEP   # write the minimal script of a finding

SEEDS is `S` or `A:B`. tests/fuzz/stateful.py checks value semantics on atlas-sized operands
(n = 16) past a forced-disk budget; this drives the same kind of sequence at a size where the
operands really are past the limit (n of 600 to 4000; `--limit` is the headroom over the process
after its imports, below one operand),
with the state (files, temporaries, cached derived values, the memory pool) carried from one
operation to the next for hundreds of steps. Up to eight objects stay alive; each step draws a new
operand (dense, symmetric, triangular, diagonal or a causal bit matrix; in RAM, past the limit or
forced to a file), a view (transpose, window, row), a product, an element-wise operation with
another object or a scalar, a reduction, a gather, an index write, `where` / `clip`, `astype`,
save and load, an in-place operator, `out=`, `A.T.copy()`, an expression consumed whole
(`(A + B) @ v`, `sum(2A + B, axis)`, `A + A.T`), a linear-algebra call (solve, inv, det, lu,
cholesky, eigvalsh in full and with k = 4) or a drop. Every result is checked against NumPy, and
every live object against its mirror every `--verify-every` steps, so a write that leaks into
another object or a stale cached value shows up later in the sequence. The mirrors are clean
memory-mapped .npy files and the oracle compares a chunk of rows at a time, so the driver's own
memory stays O(chunk) beside one generated operand: an OOM kill in a cgroup is the engine's.
Integers are compared by value (PyCauset widens where NumPy wraps; booleans count:
Differences from NumPy.md).

Each seed runs in its own process. With `--cgroup`, that process runs inside a memory cgroup of
that size (Linux, root; cgroup v1 or v2), so a step that holds more than the machine allows is an
OOM kill, not a slow machine. Every step has a time budget: past it, faulthandler writes the
Python stack and the process is killed (a freeze). After every step the process logs its RSS
(anonymous and file-backed), the files in its backing directory and their bytes, and the step's
peak; at the end every object is dropped and the backing directory must be empty and the
anonymous memory back near its level after warm-up (a leak otherwise).

Findings (DIR/findings.md, DIR/SEED.jsonl): wrong value, wrong shape, crash (signal), OOM kill,
freeze, MemoryError with the limit (a refusal: listed apart, since some are by design), any other
exception NumPy does not raise too, temp files left behind, anonymous memory creep. Every step is
a pure function of (seed, step), so `repro SEED STEP` replays the seed's history to that step and
writes the minimal script: the steps whose objects the failing step depends on."""

from __future__ import annotations

import argparse
import faulthandler
import gc
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings

import pycauset as pc  # before NumPy

import numpy as np

MIB = 1 << 20
DTYPES = ["float64", "float32", "int32", "int64", "int16", "bool", "complex128"]
NP = {"bool": np.bool_, "complex128": np.complex128, "complex64": np.complex64}
STRUCTURES = ["dense", "dense", "dense", "symmetric", "triangular", "diagonal", "causal"]
MAX_SLOTS = 8


def _drop_cache(f) -> None:
    """Drop a reference file's pages from the page cache where the system has the call (Linux);
    Windows has no per-file equivalent, so its pages stay cached (the reference is only read)."""
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def npdt(dtype: str):
    return np.dtype(NP.get(dtype, dtype))


def parse_bytes(s: str) -> int:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KMG]?)", s.upper())
    if not m:
        raise argparse.ArgumentTypeError(s)
    return int(float(m.group(1)) * {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30}[m.group(2)])


# --- measurement -------------------------------------------------------------------------

LINUX = sys.platform.startswith("linux")


def rss() -> tuple[int, int]:
    """(RssAnon, RssFile) of this process, bytes. Elsewhere (Windows): (private bytes, 0) by psutil."""
    if not LINUX:
        try:
            import psutil
            return psutil.Process().memory_info().private, 0
        except (ImportError, AttributeError):
            return 0, 0
    anon = file = 0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                anon = int(line.split()[1]) * 1024
            elif line.startswith("RssFile:"):
                file = int(line.split()[1]) * 1024
    return anon, file


def peak_reset():
    """Reset the kernel's peak RSS of this process (Linux 4.0+: write 5 to clear_refs)."""
    if not LINUX:
        return
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def peak() -> int:
    if not LINUX:
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset
        except (ImportError, AttributeError):
            return 0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return 0


def disk_use(d: str) -> tuple[int, int]:
    """(files, bytes) of the backing directory, the unlinked temporaries included.

    PyCauset unlinks a temporary file as soon as it makes it (the space comes back when the last
    mapping goes, even after a crash), so a listing misses them: they are found as this process's
    open descriptors and mappings of `d/... (deleted)`, one per inode."""
    seen: dict[tuple[int, int], int] = {}
    for root, _, files in os.walk(d):
        for name in files:
            try:
                st = os.stat(os.path.join(root, name))
            except OSError:
                continue
            seen[(st.st_dev, st.st_ino)] = allocated(st)
    if not LINUX:  # (Windows: a listing shows a file until its last handle goes)
        return len(seen), sum(seen.values())
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
            if target.startswith(d):
                st = os.stat(f"/proc/self/fd/{fd}")
                seen[(st.st_dev, st.st_ino)] = st.st_blocks * 512
        except OSError:
            continue
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].startswith(d):
                lo, hi = (int(x, 16) for x in parts[0].split("-"))
                key = (int(parts[3].split(":")[0], 16), int(parts[4]))
                seen[key] = max(seen.get(key, 0), hi - lo)
    return len(seen), sum(seen.values())


DISK_WORDS = re.compile(r"\bdisk\b|\bspace\b|backing file", re.I)


def allocated(st) -> int:
    return st.st_blocks * 512 if hasattr(st, "st_blocks") else st.st_size


def volume_used(d: str) -> int:
    return shutil.disk_usage(d).used


def visible_bytes(d: str) -> int:
    """The allocated bytes of the files a listing of `d` shows."""
    b = 0
    for root, _, files in os.walk(d):
        for name in files:
            try:
                b += allocated(os.lstat(os.path.join(root, name)))
            except OSError:
                pass
    return b


def unlinked_held(d: str) -> int:
    """Allocated bytes of unlinked files under `d` this process still holds open or mapped."""
    if not LINUX:
        return 0
    seen: dict[tuple[int, int], int] = {}
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
            if target.startswith(d) and target.endswith(" (deleted)"):
                st = os.stat(f"/proc/self/fd/{fd}")
                seen[(st.st_dev, st.st_ino)] = st.st_blocks * 512
        except OSError:
            continue
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].startswith(d) and parts[5].rstrip().endswith("(deleted)"):
                key = (int(parts[3].split(":")[0], 16), int(parts[4]))
                if key not in seen:  # mapped only: its size from the mapping (allocated <= it)
                    lo, hi = (int(x, 16) for x in parts[0].split("-"))
                    seen[key] = max(seen.get(key, 0), hi - lo)
    return sum(seen.values())


# --- the sequence ------------------------------------------------------------------------

class Skip(Exception):
    """The step does not apply to the drawn operands."""


class Wrong(Exception):
    pass


_unlinks: list[str] = []  # dropped mirrors not deleted yet (still mapped somewhere, Windows)
MIRRORS = None  # the directory of the NumPy mirrors: files, so they do not count as the process's memory


class Slot:
    """An object and its NumPy mirror. The mirror is a memory-mapped .npy file: the limit counts
    the process's private memory, and mirrors in RAM would take the room the engine is to use."""

    def __init__(self, obj, ref, hist: str, origin: int):
        self.obj, self.hist, self.origin = obj, hist, origin
        self.ref = ref

    @property
    def ref(self):
        return self._ref

    @ref.setter
    def ref(self, value):
        value = np.asarray(value)
        if MIRRORS is None or value.ndim == 0:
            self._ref = np.array(value)
            return
        path = os.path.join(MIRRORS, f"m{id(self)}_{time.monotonic_ns()}.npy")
        # Written, synced and dropped from the page cache, then mapped read-only: its pages are
        # clean cache, which a memory cgroup reclaims for free, so an OOM kill is the engine's.
        with open(path, "wb") as f:
            np.save(f, np.ascontiguousarray(value))
            f.flush()
            os.fsync(f.fileno())
            _drop_cache(f)
        self.drop_mirror()
        self._ref, self._path = np.load(path, mmap_mode="r"), path

    def drop_mirror(self):
        old = getattr(self, "_path", None)
        self._ref = None
        if old:
            _unlinks.append(old)
            self._path = None
        # Windows refuses to delete a file while a view of it is open (a NumPy array taken from the
        # old mirror may still be alive): such a file is deleted at a later drop, once it is free.
        for path in list(_unlinks):
            try:
                os.unlink(path)
            except PermissionError:
                continue
            _unlinks.remove(path)

    @property
    def dtype(self) -> str:
        return str(self.obj.dtype)


def to_np(x):
    if isinstance(x, (np.ndarray, np.generic, bool, int, float, complex)):
        return np.asarray(x)
    return np.asarray(pc.to_numpy(x, allow_huge=True))


def tolerance(dtype: str, scale: float) -> float:
    if dtype in ("float32", "complex64"):
        return 2e-4 * scale
    if dtype in ("float16", "complex_float16"):
        return 5e-2 * scale
    return 1e-9 * scale


CHUNK = 1 << 22  # bytes of one row chunk of a comparison: the oracle holds O(chunk), not O(n^2)


ORACLE_SECONDS = [0.0]  # time spent in check() and the NumPy references, per step


def check(got, ref, what: str, scale: float = 1.0, dtype: str | None = None):
    t0 = time.monotonic()
    try:
        _check(got, ref, what, scale, dtype)
    finally:
        ORACLE_SECONDS[0] += time.monotonic() - t0


def _check(got, ref, what: str, scale: float = 1.0, dtype: str | None = None):
    """`got` (a PyCauset object or NumPy value) equals `ref` within the dtype's tolerance.

    Compared a chunk of rows at a time (a PyCauset row window exported, against the mirror's
    rows), so the check itself never holds a whole matrix: in a memory cgroup an OOM kill is
    then the engine's, not the oracle's."""
    r = np.asarray(ref) if not isinstance(ref, np.ndarray) else ref
    shape = tuple(got.shape) if hasattr(got, "shape") and not isinstance(got, np.ndarray) else np.shape(got)
    if shape != r.shape:
        raise Wrong(f"{what}: shape {shape}, NumPy {r.shape}")
    if r.size == 0:
        return
    exact = r.dtype.kind in "biu" and str(getattr(got, "dtype", "")).split("_")[0] in (
        "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
    if r.ndim > 1:
        rows = max(1, CHUNK // max(1, r[0].nbytes))
    else:
        rows = r.shape[0] if r.ndim else 1
    mag = 1.0
    if not exact:
        with np.errstate(all="ignore"):
            for i in range(0, max(1, r.shape[0] if r.ndim else 1), rows):
                part = np.abs(r[i:i + rows] if r.ndim else r)
                fin = part[np.isfinite(part)]
                if fin.size:
                    mag = max(mag, float(fin.max()))
    # The less precise of the two: PyCauset keeps the smaller float type where NumPy widens
    # (Differences from NumPy.md), so a float32 result is held to float32's tolerance.
    tol = max(tolerance(dtype or str(r.dtype), scale), tolerance(str(getattr(got, "dtype", r.dtype)), scale)) * mag
    total = 0
    first = []
    n0 = r.shape[0] if r.ndim else 1
    for i in range(0, n0, rows):
        if r.ndim == 0:
            g, rr = to_np(got), r
        else:
            t0 = time.monotonic()  # the export is the engine's work (a lazy result is computed here)
            part = got[i:i + rows] if not isinstance(got, np.ndarray) else got[i:i + rows]
            g = to_np(part)
            ORACLE_SECONDS[0] -= time.monotonic() - t0
            rr = np.asarray(r[i:i + rows])
        if g.shape != rr.shape:
            raise Wrong(f"{what}: rows {i}: shape {g.shape}, NumPy {rr.shape}")
        if exact and g.dtype.kind in "biu":
            bad = g.astype(np.int64) != rr.astype(np.int64)
        else:
            with np.errstate(all="ignore"):
                gc_, rc = g.astype(np.complex128), rr.astype(np.complex128)
                bad = ~((np.abs(gc_ - rc) <= tol) | (np.isnan(gc_) & np.isnan(rc)) | (gc_ == rc))
        if bad.any():
            total += int(bad.sum())
            if len(first) < 4:
                for idx in np.argwhere(bad)[: 4 - len(first)] if bad.ndim else [()]:
                    t = tuple(int(v) for v in idx)
                    gi = (t[0] + i,) + t[1:] if t else ()
                    first.append((gi, g[t].item() if t else g.item(), rr[t].item() if t else rr.item()))
    if total:
        raise Wrong(f"{what}: {total} of {r.size} differ, first (index, got, NumPy): {first}")


def counted(*refs):
    """Exact integer operands: booleans count in `+` and `-`, and an integer result that does not
    fit is widened, not wrapped (Differences from NumPy.md, "Booleans count" and its integer
    overflow section): the oracle computes in int64 and compares values."""
    return [r.astype(np.int64) if r.dtype.kind in "biu" else r for r in refs]


BLOCK = 256


def mirror_upper(a):
    """a := triu(a) + triu(a, 1).T, in place, a block at a time."""
    n = a.shape[0]
    for i in range(0, n, BLOCK):
        d = a[i:i + BLOCK, i:i + BLOCK]
        d[...] = np.triu(d) | np.triu(d, 1).T if d.dtype == bool else np.triu(d) + np.triu(d, 1).T
        for j in range(i + BLOCK, n, BLOCK):
            a[j:j + BLOCK, i:i + BLOCK] = a[i:i + BLOCK, j:j + BLOCK].T


def zero_lower(a, k):
    """a := triu(a, k), in place, a block of rows at a time."""
    for i in range(0, a.shape[0], BLOCK):
        a[i:i + BLOCK] = np.triu(a[i:i + BLOCK], k + i)


def save_clean(path, a):
    """np.save, synced and dropped from the page cache (clean pages cost a cgroup nothing)."""
    with open(path, "wb") as f:
        np.save(f, a)
        f.flush()
        os.fsync(f.fileno())
        _drop_cache(f)


def int_matmul(a, b):
    """np.matmul, through float64 BLAS when integers are exact there (NumPy's integer matmul is
    a naive loop: 50 s at n = 2500, the oracle's time, not the engine's)."""
    if a.dtype.kind in "biu" and b.dtype.kind in "biu":
        res = np.result_type(a, b)
        ma = float(np.abs(a).max(initial=0)) if a.size else 0.0
        mb = float(np.abs(b).max(initial=0)) if b.size else 0.0
        bound = ma * mb * a.shape[-1]
        info = np.iinfo(res) if res.kind in "iu" else None
        if bound < 2 ** 52 and (info is None or bound <= info.max):
            return (a.astype(np.float64) @ b.astype(np.float64)).astype(res)
    return np.matmul(a, b)


def small_values(rng: np.random.Generator, dtype: str, shape):
    """Small exact values (k/8; integers -3..3; 30% True), made a block of rows at a time."""
    dt = npdt(dtype)
    out = np.empty(shape, dt)
    flat = out.reshape(shape[0], -1) if len(shape) > 1 else out.reshape(1, -1)
    step = max(1, (1 << 20) // max(1, flat.shape[1]))
    for i in range(0, flat.shape[0], step):
        blk = flat[i:i + step]
        if dtype == "bool":
            blk[...] = rng.random(blk.shape) < 0.3
        elif dt.kind in "iu":
            blk[...] = rng.integers(-3, 4, size=blk.shape)
        else:
            blk.real[...] = np.round(rng.uniform(-1, 1, size=blk.shape) * 8) / 8
            if dt.kind == "c":
                blk.imag[...] = np.round(rng.uniform(-1, 1, size=blk.shape) * 8) / 8
    return out


class Sequence:
    """One seed's steps. Step k draws from random.Random((seed, k)): a pure function of both."""

    def __init__(self, seed: int, n: int, files: str, record=None):
        self.seed, self.n, self.files = seed, n, files
        self.slots: list[Slot] = []
        self.record = record  # list of (step, code) for the repro script, or None
        self.counts: dict[str, int] = {}
        self.saves = files  # where save / load writes (the volume under test with --volume)

    def emit(self, step: int, code: str):
        if self.record is not None:
            self.record.append((step, code))

    # The repro script names objects by the step that made them: s<step>.
    def name(self, slot: Slot) -> str:
        return f"s{slot.origin}"

    def add(self, step, obj, ref, hist, code):
        if len(self.slots) >= MAX_SLOTS:
            self.slots.pop(0).drop_mirror()
        ref = np.asarray(ref)
        odt = str(obj.dtype)
        if ref.dtype.kind in "biu" and odt in DTYPES + ["int8", "uint8"] and npdt(odt).kind in "biu":
            ref = ref.astype(npdt(odt))  # the oracle's exact int64 values, in the object's dtype
        s = Slot(obj, ref, hist, step)
        self.slots.append(s)
        self.emit(step, f"s{step} = {code}")
        return s

    def pick(self, rng, pred=lambda s: True):
        c = [s for s in self.slots if pred(s)]
        if not c:
            raise Skip("no operand")
        return rng.choice(c)

    def side(self, rng):
        return rng.choice([self.n, self.n, self.n - rng.randrange(1, 200), self.n + rng.randrange(1, 200)])

    # -- steps --
    def step(self, k: int) -> str:
        rng = random.Random(self.seed * 1_000_003 + k)
        nrng = np.random.default_rng([self.seed, k])
        kinds = ["new", "new", "view", "binop", "binop", "scalar", "matmul", "matvec", "reduce",
                 "reduce", "gather", "write", "write", "where", "clip", "astype", "saveload",
                 "inplace", "linalg", "linalg", "drop", "verify_one", "lazy", "lazy", "out", "copyT"]
        kind = "new" if len(self.slots) < 2 else rng.choice(kinds)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return getattr(self, "do_" + kind)(k, rng, nrng)

    def do_new(self, k, rng, nrng):
        st = rng.choice(STRUCTURES)
        dt = "bool" if st == "causal" else rng.choice(DTYPES)
        n = self.n if st != "dense" else self.side(rng)
        m = self.n if st != "dense" else self.side(rng)
        storage = rng.choice([None, None, "disk", "ram"])
        a = small_values(nrng, dt, (1, m) if st == "diagonal" else (n, m))
        if st == "symmetric":
            mirror_upper(a)
        elif st in ("triangular", "causal"):
            zero_lower(a, 0 if st == "triangular" else 1)
        path = os.path.join(self.files, f"in{k}.npy")
        save_clean(path, a)
        del a
        a = np.load(path, mmap_mode="r")  # the operand's values as clean file pages
        load = f"np.load(F + '/in{k}.npy')"
        st_arg = f", storage={storage!r}" if storage in ("disk",) else ""
        ref = a
        if st == "dense":
            obj = pc.matrix(a, dtype=dt, storage=storage if storage == "disk" else None)
            code = f"pc.matrix({load}, dtype={dt!r}{st_arg})"
        elif st == "symmetric":
            obj = pc.symmetric(pc.matrix(a, dtype=dt))
            code = f"pc.symmetric(pc.matrix({load}, dtype={dt!r}))"
        elif st == "triangular":
            obj = pc.triu(pc.matrix(a, dtype=dt))
            code = f"pc.triu(pc.matrix({load}, dtype={dt!r}))"
        elif st == "diagonal":
            d = np.array(a[0])
            obj = pc.diag(pc.vector(d, dtype=dt))
            code = f"pc.diag(pc.vector({load}[0], dtype={dt!r}))"
            ref = np.diag(d)
        else:
            obj = pc.causal_matrix(a)
            code = f"pc.causal_matrix({load})"
        check(obj, ref, f"new {st}")
        self.add(k, obj, ref, f"{st}/{dt}/{n}x{m}", code)
        return f"new {st} {dt} {n}x{m} {storage}"

    def do_view(self, k, rng, nrng):
        s = self.pick(rng, lambda s: s.ref.ndim == 2 and min(s.ref.shape) >= 2)
        R, C = s.ref.shape
        v = rng.choice(["T", "win", "win", "row_block", "Twin"])
        i0, j0 = rng.randrange(0, R // 2), rng.randrange(0, C // 2)
        i1, j1 = rng.randrange(i0 + 1, R + 1), rng.randrange(j0 + 1, C + 1)
        x = self.name(s)
        if v == "T":
            obj, ref, code = s.obj.T, s.ref.T, f"{x}.T"
        elif v == "win":
            obj, ref, code = s.obj[i0:i1, j0:j1], s.ref[i0:i1, j0:j1], f"{x}[{i0}:{i1}, {j0}:{j1}]"
        elif v == "row_block":
            obj, ref, code = s.obj[i0:i1], s.ref[i0:i1], f"{x}[{i0}:{i1}]"
        else:
            obj, ref, code = s.obj.T[j0:j1, i0:i1], s.ref.T[j0:j1, i0:i1], f"{x}.T[{j0}:{j1}, {i0}:{i1}]"
        check(obj, ref, f"view {v} of {s.hist}", dtype=s.dtype)
        self.add(k, obj, ref, f"{v}({s.hist})", code)
        return f"view {v} {s.hist}"

    def numpy_result(self, f, *refs):
        t0 = time.monotonic()
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = f(*refs)
        ORACLE_SECONDS[0] += time.monotonic() - t0
        return out

    def keep_result(self, k, obj, ref, hist, code, keep_p, rng):
        if rng.random() < keep_p and getattr(obj, "ndim", 0) == 2 and np.isfinite(
                np.asarray(ref, dtype=np.complex128)).all():
            self.add(k, obj, ref, hist, code)
        else:
            self.emit(k, f"_ = {code}")

    def do_binop(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        b = self.pick(rng, lambda s: s.ref.shape == a.ref.shape)
        op = rng.choice(["+", "-", "*", "maximum", "==", "<", "&"])
        if op == "&" and not (a.ref.dtype.kind in "biu" and b.ref.dtype.kind in "biu"):
            op = "+"
        if op == "-" and a.ref.dtype == bool and b.ref.dtype == bool:
            op = "^"
        x, y = self.name(a), self.name(b)
        if op == "maximum":
            obj = pc.maximum(a.obj, b.obj)
            ref = self.numpy_result(np.maximum, a.ref, b.ref)
            code = f"pc.maximum({x}, {y})"
        else:
            obj = eval(f"A {op} B", {"A": a.obj, "B": b.obj})
            ra, rb = counted(a.ref, b.ref) if op in "+-*" else (a.ref, b.ref)
            ref = self.numpy_result(lambda p, q: eval(f"p {op} q", {"p": p, "q": q}), ra, rb)
            code = f"{x} {op} {y}"
        self.emit(k, f"# {code}: {a.hist} {op} {b.hist}")
        check(obj, ref, f"{a.hist} {op} {b.hist}", scale=2, dtype=str(obj.dtype))
        self.keep_result(k, obj, ref, f"({a.hist}{op}{b.hist})", code, 0.4, rng)
        return f"binop {op} {a.dtype} {b.dtype}"

    def do_scalar(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        op = rng.choice(["+", "*", "-", "/", ">", "**"])
        c = rng.choice([2, 3, 0.5, -1.5])
        if op == "**":
            c = 2
        x = self.name(a)
        obj = eval(f"A {op} c", {"A": a.obj, "c": c})
        if a.ref.dtype == bool and op == "**":
            raise Skip("bool ** int")
        ra = counted(a.ref)[0] if op in "+-*" and isinstance(c, int) else a.ref
        ref = self.numpy_result(lambda p: eval(f"p {op} c", {"p": p, "c": c}), ra)
        code = f"{x} {op} {c!r}"
        check(obj, ref, f"{a.hist} {op} {c}", scale=2, dtype=str(obj.dtype))
        self.keep_result(k, obj, ref, f"({a.hist}{op}{c})", code, 0.3, rng)
        return f"scalar {op} {a.dtype}"

    def do_matmul(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        b = self.pick(rng, lambda s: s.ref.ndim == 2 and s.ref.shape[0] == a.ref.shape[1])
        x, y = self.name(a), self.name(b)
        obj = a.obj @ b.obj
        ra, rb = a.ref, b.ref
        if ra.dtype.kind in "biu" and rb.dtype.kind in "biu":  # bits count paths; integers widen
            ra, rb = counted(ra, rb)
        ref = self.numpy_result(int_matmul, ra, rb)
        code = f"{x} @ {y}"
        check(obj, ref, f"{a.hist} @ {b.hist}", scale=a.ref.shape[1], dtype=str(obj.dtype))
        what = f"matmul {a.dtype} {b.dtype} {a.ref.shape}x{b.ref.shape}"
        self.keep_result(k, obj, ref, f"({a.hist}@{b.hist})", code, 0.3, rng)
        return what

    def do_matvec(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        t = rng.random() < 0.4
        cols = rng.choice([1, 1, 3, 16])
        m = a.ref.shape[0] if t else a.ref.shape[1]
        v = small_values(nrng, "float64", (m,) if cols == 1 else (m, cols))
        np.save(os.path.join(self.files, f"v{k}.npy"), v)
        x = self.name(a)
        pv = pc.vector(v) if cols == 1 else pc.matrix(v)
        mk = "pc.vector" if cols == 1 else "pc.matrix"
        if t:
            obj, ref, code = a.obj.T @ pv, a.ref.T @ v, f"{x}.T @ {mk}(np.load(F + '/v{k}.npy'))"
        else:
            obj, ref, code = a.obj @ pv, a.ref @ v, f"{x} @ {mk}(np.load(F + '/v{k}.npy'))"
        self.emit(k, f"_ = {code}")
        check(obj, ref, f"{a.hist}{'.T' if t else ''} @ v[{cols}]", scale=m, dtype=str(obj.dtype))
        return f"matvec {a.dtype} T={t} cols={cols}"

    def do_reduce(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        f = rng.choice(["sum", "sum0", "sum1", "max", "min", "mean", "trace", "norm", "any", "count_nonzero"])
        x = self.name(a)
        r = a.ref
        if f in ("max", "min") and r.dtype.kind == "c":
            f = "sum"
        table = {
            "sum": (lambda o: pc.sum(o), lambda r: np.sum(r), f"pc.sum({x})"),
            "sum0": (lambda o: pc.sum(o, axis=0), lambda r: np.sum(r, axis=0), f"pc.sum({x}, axis=0)"),
            "sum1": (lambda o: pc.sum(o, axis=1), lambda r: np.sum(r, axis=1), f"pc.sum({x}, axis=1)"),
            "max": (lambda o: pc.max(o), lambda r: np.max(r), f"pc.max({x})"),
            "min": (lambda o: pc.min(o), lambda r: np.min(r), f"pc.min({x})"),
            "mean": (lambda o: pc.mean(o), lambda r: np.mean(r), f"pc.mean({x})"),
            "trace": (lambda o: pc.trace(o), lambda r: np.trace(r), f"pc.trace({x})"),
            "norm": (lambda o: pc.norm(o), lambda r: np.linalg.norm(r), f"pc.norm({x})"),
            "any": (lambda o: pc.any(o) if hasattr(pc, "any") else o.any(), lambda r: np.any(r), f"{x}.any()"),
            "count_nonzero": (lambda o: pc.count_nonzero(o), lambda r: np.count_nonzero(r),
                              f"pc.count_nonzero({x})"),
        }
        po, nf, code = table[f]
        if f == "trace" and r.shape[0] != r.shape[1]:
            raise Skip("trace of a rectangle")
        self.emit(k, f"_ = {code}")
        got = po(a.obj)
        ref = self.numpy_result(nf, r)
        dt = str(np.asarray(ref).dtype)
        if a.dtype == "float32":
            dt = "float32"
        check(got, ref, f"{f}({a.hist})", scale=max(r.shape), dtype=dt)
        return f"reduce {f} {a.dtype}"

    def do_gather(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        R, C = a.ref.shape
        how = rng.choice(["rows", "cols", "both", "mask_rows", "elems"])
        x = self.name(a)
        ri = sorted(rng.sample(range(R), min(R, rng.choice([1, 7, 64]))))
        ci = sorted(rng.sample(range(C), min(C, rng.choice([1, 7, 64]))))
        if rng.random() < 0.5:
            rng.shuffle(ri)
        if how == "rows":
            obj, ref, code = a.obj[ri], a.ref[ri], f"{x}[{ri}]"
        elif how == "cols":
            obj, ref, code = a.obj[:, ci], a.ref[:, ci], f"{x}[:, {ci}]"
        elif how == "both":
            obj, ref, code = a.obj[np.ix_(ri, ci)], a.ref[np.ix_(ri, ci)], f"{x}[np.ix_({ri}, {ci})]"
        elif how == "mask_rows":
            mask = np.zeros(R, bool)
            mask[ri] = True
            obj, ref, code = a.obj[mask], a.ref[mask], f"{x}[np.isin(np.arange({R}), {sorted(ri)})]"
        else:
            m = min(len(ri), len(ci))
            obj, ref = a.obj[ri[:m], ci[:m]], a.ref[ri[:m], ci[:m]]
            code = f"{x}[{ri[:m]}, {ci[:m]}]"
        self.emit(k, f"_ = {code}")
        check(obj, ref, f"gather {how} of {a.hist}", dtype=a.dtype)
        return f"gather {how} {a.dtype}"

    def do_write(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        R, C = a.ref.shape
        x = self.name(a)
        how = rng.choice(["slice_scalar", "slice_array", "rows_scalar", "elem", "mask"])
        dt = a.ref.dtype
        val = {"b": True}.get(dt.kind, 2)
        i0, j0 = rng.randrange(0, R), rng.randrange(0, C)
        i1, j1 = rng.randrange(i0 + 1, R + 1), rng.randrange(j0 + 1, C + 1)
        new = a.ref.copy()
        if how == "slice_scalar":
            code = f"{x}[{i0}:{i1}, {j0}:{j1}] = {val!r}"
            new[i0:i1, j0:j1] = val
        elif how == "slice_array":
            blk = small_values(nrng, a.dtype if a.dtype in DTYPES else "float64", (i1 - i0, j1 - j0)).astype(dt)
            np.save(os.path.join(self.files, f"w{k}.npy"), blk)
            code = f"{x}[{i0}:{i1}, {j0}:{j1}] = np.load(F + '/w{k}.npy')"
            new[i0:i1, j0:j1] = blk
        elif how == "rows_scalar":
            ri = sorted(rng.sample(range(R), min(R, 5)))
            code = f"{x}[{ri}] = {val!r}"
            new[ri] = val
        elif how == "elem":
            code = f"{x}[{i0}, {j0}] = {val!r}"
            new[i0, j0] = val
        else:
            code = f"{x}[{x} > 0] = 0" if dt.kind != "b" else f"{x}[{x}] = False"
            new[new > 0] = 0
        # A structured object refuses a write that breaks its structure; its mirror rule for one
        # that keeps it (symmetric: the mirrored element too) is the engine's to say, so the
        # mirror is re-read after the write and only the dense ones are checked exactly.
        dense = type(a.obj).__name__ == "DenseMatrix"
        try:
            exec(code.replace(x, "A").replace("np.load(F + ", "np.load(FILES + "),
                 {"A": a.obj, "np": np, "FILES": self.files})
        except (TypeError, ValueError) as e:
            if dense:
                raise
            self.emit(k, f"# refused on {type(a.obj).__name__}: {code}")
            return f"write {how} refused ({type(e).__name__})"
        self.emit(k, code)
        if dense:
            a.ref = new
            check(a.obj, a.ref, f"write {how} on {a.hist}", dtype=a.dtype)
        else:
            a.ref = to_np(a.obj)  # structured: take the engine's mirror rule, check others later
        a.hist += f"|w{k}"
        return f"write {how} {a.dtype} {type(a.obj).__name__}"

    def do_where(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        b = self.pick(rng, lambda s: s.ref.shape == a.ref.shape)
        x, y = self.name(a), self.name(b)
        obj = pc.where(a.obj > 0, a.obj, b.obj)
        ref = np.where(a.ref > 0, a.ref, b.ref)
        code = f"pc.where({x} > 0, {x}, {y})"
        check(obj, ref, f"where({a.hist} > 0, ., {b.hist})", dtype=str(ref.dtype))
        self.keep_result(k, obj, ref, f"where({a.hist})", code, 0.3, rng)
        return f"where {a.dtype} {b.dtype}"

    def do_clip(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2 and s.ref.dtype.kind in "fiu")
        x = self.name(a)
        obj = pc.clip(a.obj, -1, 1)
        ref = np.clip(a.ref, -1, 1)
        code = f"pc.clip({x}, -1, 1)"
        check(obj, ref, f"clip({a.hist})", dtype=a.dtype)
        self.keep_result(k, obj, ref, f"clip({a.hist})", code, 0.3, rng)
        return f"clip {a.dtype}"

    def do_astype(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2 and s.ref.dtype.kind != "c")
        t = rng.choice(["float64", "float32", "int32", "int64"])
        x = self.name(a)
        obj = a.obj.astype(t)
        ref = a.ref.astype(npdt(t))
        code = f"{x}.astype({t!r})"
        check(obj, ref, f"{a.hist}.astype({t})", dtype=t)
        self.keep_result(k, obj, ref, f"{t}({a.hist})", code, 0.5, rng)
        return f"astype {a.dtype}->{t}"

    def do_saveload(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        x = self.name(a)
        how = rng.choice(["pyc", "pyc", "npy"])
        if how == "pyc":
            path = os.path.join(self.saves, f"f{k}.pyc")
            pc.save(a.obj, path)
            obj = pc.load(path)
            code = f"(pc.save({x}, F + '/f{k}.pyc'), pc.load(F + '/f{k}.pyc'))[1]"
        else:
            path = os.path.join(self.saves, f"f{k}.npy")
            pc.save_npy(a.obj, path)
            obj = pc.load_npy(path)
            code = f"(pc.save_npy({x}, F + '/f{k}.npy'), pc.load_npy(F + '/f{k}.npy'))[1]"
            back = np.load(path, mmap_mode="r")
            check(back, a.ref, f"np.load(save_npy({a.hist}))", dtype=a.dtype)
        check(obj, a.ref, f"load(save {how}({a.hist}))", dtype=a.dtype)
        self.add(k, obj, a.ref, f"load({a.hist})", code)
        return f"saveload {how} {a.dtype} {type(a.obj).__name__}"

    def do_inplace(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2 and type(s.obj).__name__ == "DenseMatrix"
                      and s.ref.dtype.kind in "fic")
        b = self.pick(rng, lambda s: s.ref.shape == a.ref.shape)
        op = rng.choice(["+=", "*=", "-="])
        use_b = rng.random() < 0.6
        x = self.name(a)
        rhs_o, rhs_r, rhs_c = (b.obj, b.ref, self.name(b)) if use_b else (2, 2, "2")
        new = a.ref.copy()
        try:
            res = np.result_type(new, rhs_r)
            if res != new.dtype:
                raise Skip("NumPy would refuse the cast")
            exec(f"new {op} r", {"new": new, "r": rhs_r})
        except Skip:
            raise
        except Exception:
            raise Skip("NumPy refuses")
        before = a.obj
        o = a.obj
        try:
            o = eval("_f(o, r)", {"_f": _inplace_fn(op), "o": o, "r": rhs_o})
        except TypeError as e:
            if "no casting" in str(e):  # PyCauset keeps the smaller float type; A op= x takes no casting
                raise Skip("in place into another dtype")
            raise
        self.emit(k, f"{x} {op} {rhs_c}")
        a.obj = o
        a.ref = new
        check(a.obj, a.ref, f"{a.hist} {op} {rhs_c}", scale=2, dtype=a.dtype)
        a.hist += f"|{op}{k}"
        del before
        return f"inplace {op} {a.dtype} with {'obj' if use_b else 'scalar'}"

    def do_linalg(self, k, rng, nrng):
        f = rng.choice(["solve", "inv", "det", "lu", "cholesky", "eigvalsh", "eigvalsh_k", "slogdet"])
        dt = rng.choice(["float64", "float64", "float32"])
        n = min(self.n, rng.choice([300, 700, self.n]))
        a = small_values(nrng, dt, (n, n)).astype(np.float64)
        if f in ("cholesky", "eigvalsh", "eigvalsh_k"):
            a = a @ a.T / n + np.eye(n) * 2
            a = (a + a.T) / 2
        else:
            a = a + np.eye(n) * n / 4
        a = a.astype(npdt(dt))
        np.save(os.path.join(self.files, f"L{k}.npy"), a)
        storage = rng.choice([None, "disk"])
        load = f"np.load(F + '/L{k}.npy')"
        sarg = ", storage='disk'" if storage else ""
        A_ = pc.matrix(a, storage=storage)
        if f in ("eigvalsh", "eigvalsh_k", "cholesky") and rng.random() < 0.5:
            A_ = pc.symmetric(A_)
            mk = f"pc.symmetric(pc.matrix({load}{sarg}))"
        else:
            mk = f"pc.matrix({load}{sarg})"
        self.emit(k, f"L = {mk}")
        scale = n * 50
        tol_dt = dt
        if f == "solve":
            b = small_values(nrng, "float64", (n,)).astype(npdt(dt))
            np.save(os.path.join(self.files, f"b{k}.npy"), b)
            self.emit(k, f"_ = pc.solve(L, pc.vector(np.load(F + '/b{k}.npy')))")
            check(pc.solve(A_, pc.vector(b)), np.linalg.solve(a, b), "solve", scale, tol_dt)
        elif f == "inv":
            self.emit(k, "_ = pc.inv(L)")
            check(pc.inv(A_), np.linalg.inv(a), "inv", scale, tol_dt)
        elif f == "det":
            self.emit(k, "_ = pc.slogdet(L)")
            s, l = pc.slogdet(A_)
            s0, l0 = np.linalg.slogdet(a)
            check(np.array([float(s), float(l) / n]), np.array([s0, l0 / n]), "slogdet", scale, tol_dt)
        elif f == "slogdet":
            self.emit(k, "_ = pc.det(L[:40, :40])")
            check(pc.det(A_[:40, :40]), np.linalg.det(a[:40, :40]), "det(window)", 4000, tol_dt)
        elif f == "lu":
            self.emit(k, "p, Lo, U = pc.lu(L)")
            p, Lo, U = pc.lu(A_)
            rec = (to_np(Lo).astype(np.float64) @ to_np(U).astype(np.float64))[to_np(p)]
            check(rec, a, "(L @ U)[p]", scale, tol_dt)
        elif f == "cholesky":
            self.emit(k, "_ = pc.cholesky(L)")
            Lc = to_np(pc.cholesky(A_))
            check(Lc, np.linalg.cholesky(a.astype(np.float64)), "cholesky", scale, tol_dt)
        elif f == "eigvalsh":
            self.emit(k, "_ = pc.eigvalsh(L)")
            check(np.sort(to_np(pc.eigvalsh(A_))), np.linalg.eigvalsh(a.astype(np.float64)), "eigvalsh", scale,
                  tol_dt)
        else:
            self.emit(k, "_ = pc.eigvalsh(L, k=4)")
            got = np.sort(to_np(pc.eigvalsh(A_, k=4)))
            w = np.linalg.eigvalsh(a.astype(np.float64))
            top = np.sort(w[np.argsort(-np.abs(w))[:4]])
            check(got, top, "eigvalsh k=4", scale * 10, tol_dt)
        del A_
        return f"linalg {f} {dt} n={n} {storage}"

    def do_lazy(self, k, rng, nrng):
        """An expression consumed whole: (A op B) @ v, sum(A op B, axis), (A + A.T) kept, A.T @ v."""
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        b = self.pick(rng, lambda s: s.ref.shape == a.ref.shape)
        x, y = self.name(a), self.name(b)
        form = rng.choice(["sum_matvec", "sum_axis", "plus_T", "scaled_matvec"])
        if form == "plus_T" and a.ref.shape[0] != a.ref.shape[1]:
            form = "sum_axis"
        ar, br = a.ref, b.ref  # row blocks below, each counted (int64) as it is read
        if ar.dtype.kind in "biu" or br.dtype.kind in "biu":
            ar, br = counted(np.asarray(ar), np.asarray(br))
        with np.errstate(all="ignore"):
            if form == "sum_matvec":
                v = small_values(nrng, "float64", (a.ref.shape[1],))
                np.save(os.path.join(self.files, f"v{k}.npy"), v)
                obj = (a.obj + b.obj) @ pc.vector(v)
                ref = np.concatenate([(ar[i:i + BLOCK] + br[i:i + BLOCK]) @ v for i in range(0, len(ar), BLOCK)])
                code = f"({x} + {y}) @ pc.vector(np.load(F + '/v{k}.npy'))"
                scale = a.ref.shape[1]
            elif form == "sum_axis":
                ax = rng.choice([0, 1])
                obj = pc.sum(a.obj * 2 + b.obj, axis=ax)
                parts = [np.sum(ar[i:i + BLOCK] * 2 + br[i:i + BLOCK], axis=ax) for i in range(0, len(ar), BLOCK)]
                ref = np.sum(parts, axis=0) if ax == 0 else np.concatenate(parts)
                code = f"pc.sum({x} * 2 + {y}, axis={ax})"
                scale = a.ref.shape[ax]
            elif form == "plus_T":
                obj = a.obj + a.obj.T
                ref = ar + ar.T
                code = f"{x} + {x}.T"
                scale = 2
            else:
                v = small_values(nrng, "float64", (a.ref.shape[0],))
                np.save(os.path.join(self.files, f"v{k}.npy"), v)
                obj = (a.obj * 2.5).T @ pc.vector(v)
                rr = a.ref
                ref = sum(rr[i:i + BLOCK].T @ v[i:i + BLOCK] for i in range(0, len(rr), BLOCK)) * 2.5
                code = f"({x} * 2.5).T @ pc.vector(np.load(F + '/v{k}.npy'))"
                scale = a.ref.shape[0]
        dt = str(obj.dtype)
        check(obj, ref, f"lazy {form} of {a.hist}, {b.hist}", scale=scale, dtype=dt)
        self.keep_result(k, obj, ref, f"{form}({a.hist})", code, 0.3 if form == "plus_T" else 0, rng)
        return f"lazy {form} {a.dtype} {b.dtype}"

    def do_out(self, k, rng, nrng):
        """pc.add / multiply into an existing object of the same shape and dtype (out=)."""
        c = self.pick(rng, lambda s: s.ref.ndim == 2 and type(s.obj).__name__ == "DenseMatrix"
                      and s.ref.dtype.kind in "fc")
        a = self.pick(rng, lambda s: s.ref.shape == c.ref.shape and s is not c)
        b = self.pick(rng, lambda s: s.ref.shape == c.ref.shape and s is not c)
        f = rng.choice(["add", "multiply"])
        with np.errstate(all="ignore"):
            r = getattr(np, f)(a.ref, b.ref)
        if not np.can_cast(r.dtype, c.ref.dtype, "same_kind"):
            raise Skip("NumPy refuses the cast")
        new = r.astype(c.ref.dtype)
        code = f"pc.{f}({self.name(a)}, {self.name(b)}, out={self.name(c)})"
        try:
            res = getattr(pc, f)(a.obj, b.obj, out=c.obj)
        except TypeError as e:
            if "no casting" in str(e):  # out= takes no casting (Differences from NumPy.md)
                raise Skip("out= of another dtype")
            raise
        self.emit(k, code)
        if res is not c.obj:
            raise Wrong(f"{code}: returned a new object, not out")
        c.ref = new
        c.hist += f"|out{k}"
        check(c.obj, c.ref, code, scale=2, dtype=c.dtype)
        return f"out {f} {a.dtype} {b.dtype} -> {c.dtype}"

    def do_copyT(self, k, rng, nrng):
        a = self.pick(rng, lambda s: s.ref.ndim == 2)
        x = self.name(a)
        obj = a.obj.T.copy()
        code = f"{x}.T.copy()"
        check(obj, a.ref.T, code, dtype=a.dtype)
        self.add(k, obj, a.ref.T, f"Tcopy({a.hist})", code)
        return f"copyT {a.dtype} {type(a.obj).__name__}"

    def do_drop(self, k, rng, nrng):
        if len(self.slots) <= 2:
            raise Skip("keep two")
        s = self.pick(rng)
        self.slots.remove(s)
        s.drop_mirror()
        self.emit(k, f"del {self.name(s)}")
        return f"drop {s.hist}"

    def do_verify_one(self, k, rng, nrng):
        s = self.pick(rng)
        self.emit(k, f"_ = pc.to_numpy({self.name(s)})")
        check(s.obj, s.ref, f"live object {s.hist} (made at step {s.origin})", dtype=s.dtype)
        return f"verify {s.hist}"

    def verify_all(self, k):
        for s in self.slots:
            check(s.obj, s.ref, f"live object {s.hist} (made at step {s.origin}), checked after step {k}",
                  dtype=s.dtype)


def _inplace_fn(op):
    def f(o, r):
        if op == "+=":
            o += r
        elif op == "-=":
            o -= r
        else:
            o *= r
        return o
    return f


# --- the child process -------------------------------------------------------------------

def child(args):
    out = args.out
    vol = args.volume or out
    backing = os.path.join(vol, f"backing{args.seed}")
    files = os.path.join(out, f"files{args.seed}")
    saves = os.path.join(vol, f"saves{args.seed}")
    for d in (backing, files, saves):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    warnings.simplefilter("ignore")
    pc.set_backing_dir(backing)
    pc.set_progress(False)
    global MIRRORS
    MIRRORS = os.path.join(out, f"mirrors{args.seed}")
    shutil.rmtree(MIRRORS, ignore_errors=True)
    os.makedirs(MIRRORS)
    if args.limit:  # headroom over what the process holds after its imports
        pc.set_memory_limit(rss()[0] + args.limit)
    log = open(os.path.join(out, f"{args.seed}.jsonl"), "w", buffering=1)
    stack = open(os.path.join(out, f"{args.seed}.stack"), "w")
    if args.big:  # formula-valued objects of gigabytes (tests/stress/big.py): no mirrors
        from tests.stress import big
        big.Wrong, big.Skip = Wrong, Skip
        seq = big.BigSequence(args.seed, args.n, saves)
    else:
        seq = Sequence(args.seed, args.n, files)
    seq.saves = saves
    base_anon = None
    vol_base = volume_used(vol) if args.volume else 0

    def write(rec):
        log.write(json.dumps(rec) + "\n")

    for k in range(args.steps):
        write({"step": k, "phase": "begin"})
        faulthandler.dump_traceback_later(args.step_timeout, exit=True, file=stack)
        peak_reset()
        ORACLE_SECONDS[0] = 0.0
        t = time.monotonic()
        rec = {"step": k, "phase": "end"}
        try:
            rec["op"] = seq.step(k)
            if args.verify_every and k % args.verify_every == args.verify_every - 1:
                seq.verify_all(k)
            rec["status"] = "ok"
        except Skip as e:
            rec["status"] = "skip"
            rec["op"] = str(e)
        except Wrong as e:
            rec["status"] = "wrong"
            rec["error"] = str(e)
        except MemoryError as e:
            rec["status"] = "disk refused" if DISK_WORDS.search(str(e)) else "refused"
            rec["error"] = f"MemoryError: {e}"
        except Exception as e:
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["trace"] = traceback.format_exc()[-1500:]
        faulthandler.cancel_dump_traceback_later()
        rec["seconds"] = round(time.monotonic() - t, 3)
        rec["oracle_seconds"] = round(ORACLE_SECONDS[0], 3)  # the engine's share: seconds less this
        anon, filerss = rss()
        rec["anon_mib"] = round(anon / MIB, 1)
        rec["file_mib"] = round(filerss / MIB, 1)
        rec["peak_mib"] = round(peak() / MIB, 1)
        rec["tmp_files"], b = disk_use(backing)
        rec["tmp_mib"] = round(b / MIB, 1)
        rec["live"] = len(seq.slots)
        if args.volume:
            used = volume_used(vol) - vol_base
            visible = visible_bytes(vol)
            held = unlinked_held(vol)
            # A file whose last mapping just went gives its blocks back over a moment (a 1 GB
            # temporary closed off the caller's thread: about 1 GB "unexplained" for one step, gone
            # by the next): the gap counts only if it outlasts two seconds.
            settle = time.monotonic()
            while used - visible - held > args.vol_slack and time.monotonic() - settle < 2.0:
                time.sleep(0.1)
                used, visible, held = volume_used(vol) - vol_base, visible_bytes(vol), unlinked_held(vol)
            rec["vol_settle_s"] = round(time.monotonic() - settle, 2)
            rec["vol_used_mib"] = round(used / MIB, 1)
            rec["vol_visible_mib"] = round(visible / MIB, 1)
            rec["vol_unlinked_mib"] = round(held / MIB, 1)
            rec["vol_unexplained_mib"] = round((used - visible - held) / MIB, 1)
        if k == 10:
            base_anon = anon
        write(rec)
        if rec["status"] == "wrong" and args.stop_on_wrong:
            break
    # The end: drop everything; the backing directory must empty and the memory come back.
    while seq.slots:
        seq.slots.pop().drop_mirror()
    gc.collect()
    time.sleep(0.5)
    pool = pc.get_memory_pool()
    pc.set_memory_pool(0)  # the pool's buffers are kept on purpose (up to its limit): not a leak
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)  # freed heap pages glibc kept
    except OSError:
        pass
    anon, _ = rss()
    n_left, b_left = disk_use(backing)
    write({"phase": "final", "tmp_files": n_left, "tmp_mib": round(b_left / MIB, 1),
           "anon_mib": round(anon / MIB, 1), "base_anon_mib": round((base_anon or 0) / MIB, 1),
           "left": sorted(os.listdir(backing))[:20], "pool": pool, "counts": seq.counts})
    log.close()


# --- the parent: cgroups, supervision, findings ------------------------------------------

class Cgroup:
    def __init__(self, name: str, limit: int):
        self.v2 = os.path.exists("/sys/fs/cgroup/cgroup.controllers")
        root = "/sys/fs/cgroup" if self.v2 else "/sys/fs/cgroup/memory"
        self.path = os.path.join(root, name)
        os.makedirs(self.path, exist_ok=True)
        if self.v2:
            self._w("memory.max", str(limit))
            self._w("memory.swap.max", "0")
        else:
            self._w("memory.limit_in_bytes", str(limit))
            try:
                self._w("memory.memsw.limit_in_bytes", str(limit))
            except OSError:
                pass

    def _w(self, f, v):
        with open(os.path.join(self.path, f), "w") as fh:
            fh.write(v)

    def _r(self, f):
        try:
            with open(os.path.join(self.path, f)) as fh:
                return fh.read()
        except OSError:
            return ""

    def add(self, pid: int):
        self._w("cgroup.procs", str(pid))

    def oom_kills(self) -> int:
        if self.v2:
            m = re.search(r"oom_kill (\d+)", self._r("memory.events"))
        else:
            m = re.search(r"oom_kill (\d+)", self._r("memory.oom_control"))
        return int(m.group(1)) if m else 0

    def peak(self) -> int:
        v = self._r("memory.peak" if self.v2 else "memory.max_usage_in_bytes").strip()
        return int(v) if v.isdigit() else 0

    def stat(self) -> dict[str, int]:
        """The cgroup's anonymous memory, page cache and its dirty / writeback part, MiB."""
        st = dict(l.split() for l in self._r("memory.stat").splitlines() if len(l.split()) == 2)
        keys = (("anon", "rss", "anon"), ("cache", "cache", "file"), ("dirty", "dirty", "file_dirty"),
                ("writeback", "writeback", "file_writeback"), ("mapped", "mapped_file", "file_mapped"))
        return {k: int(st.get(v2 if self.v2 else v1, 0)) >> 20 for k, v1, v2 in keys}

    def remove(self):
        try:
            os.rmdir(self.path)
        except OSError:
            pass


def run_seed(seed, args) -> dict:
    cmd = [sys.executable, "-m", "tests.stress.sequences", "child", str(seed), "--steps", str(args.steps),
           "--n", str(args.n), "--limit", str(args.limit or 0), "--step-timeout", str(args.step_timeout),
           "--verify-every", str(args.verify_every), "--out", args.out]
    if args.stop_on_wrong:
        cmd.append("--stop-on-wrong")
    if args.big:
        cmd.append("--big")
    if args.volume:
        cmd += ["--volume", args.volume]
        vol_before = volume_used(args.volume)
    # --kill-after A:B: SIGKILL the seed at a time drawn in [A, B] s (the same for a seed), to
    # see what a killed process leaves on the volume (files, space).
    kill_at = None
    if args.kill_after:
        lo, _, hi = args.kill_after.partition(":")
        kill_at = random.Random(seed).uniform(float(lo), float(hi or lo))
    started = time.monotonic()
    killed = False
    cg = Cgroup(f"pycauset-stress-{os.getpid()}-{seed}", args.cgroup) if args.cgroup else None
    # The child joins the cgroup before it imports anything: a pipe holds it until then.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, ["python", os.environ.get("PYTHONPATH")])))
    err = open(os.path.join(args.out, f"{seed}.stderr"), "w")
    if cg:
        rfd, wfd = os.pipe()
        proc = subprocess.Popen([sys.executable, "-c",
                                 f"import os,sys; os.read({rfd},1); os.execv(sys.executable, {cmd!r})"],
                                pass_fds=(rfd,), env=env, stdout=subprocess.DEVNULL, stderr=err)
        os.close(rfd)
        cg.add(proc.pid)
        os.write(wfd, b"x")
        os.close(wfd)
    else:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=err)
    logp = os.path.join(args.out, f"{seed}.jsonl")
    last_size, last_change = -1, time.monotonic()
    killed_for_freeze = False
    last_stat = {}
    while proc.poll() is None:
        time.sleep(0.2 if kill_at else 1)
        if kill_at is not None and not killed and time.monotonic() - started > kill_at:
            proc.kill()
            killed = True
        if cg:
            st = cg.stat()
            if st["anon"] or st["cache"]:
                last_stat = st
        size = os.path.getsize(logp) if os.path.exists(logp) else 0
        if size != last_size:
            last_size, last_change = size, time.monotonic()
        elif time.monotonic() - last_change > args.step_timeout + 60:  # faulthandler did not fire
            native = subprocess.run(["gdb", "-p", str(proc.pid), "-batch", "-ex", "thread apply all bt 12"],
                                    capture_output=True, text=True, timeout=120).stdout if shutil.which(
                "gdb") else ""
            with open(os.path.join(args.out, f"{seed}.native_stack"), "w") as f:
                f.write(native)
            proc.kill()
            killed_for_freeze = True
    res = {"seed": seed, "returncode": proc.returncode, "oom": cg.oom_kills() if cg else 0,
           "cgroup_peak_mib": round(cg.peak() / MIB, 1) if cg else None, "frozen": killed_for_freeze,
           "last_stat": last_stat, "killed": killed}
    if cg:
        cg.remove()
    if args.volume:
        # After the exit: what the volume still holds past its level before the seed, against the
        # files a listing shows (the seed's backing directory and saves; they are removed next).
        time.sleep(1)
        names = []
        for d in (f"backing{seed}", f"saves{seed}"):
            for root, _, files in os.walk(os.path.join(args.volume, d)):
                names += [os.path.relpath(os.path.join(root, f), args.volume) for f in files]
        visible = visible_bytes(args.volume)
        used = volume_used(args.volume) - vol_before
        res["vol_after_exit_mib"] = round(used / MIB, 1)
        res["vol_unexplained_after_exit_mib"] = round((used - visible) / MIB, 1)
        res["left_in_backing"] = [n for n in names if n.startswith("backing")][:20]
        for d in (f"backing{seed}", f"saves{seed}"):
            shutil.rmtree(os.path.join(args.volume, d), ignore_errors=True)
        time.sleep(0.5)
        res["vol_after_cleanup_mib"] = round((volume_used(args.volume) - vol_before) / MIB, 1)
    return res


def summarize(seed, res, args) -> list[str]:
    logp = os.path.join(args.out, f"{seed}.jsonl")
    recs = [json.loads(l) for l in open(logp)] if os.path.exists(logp) else []
    ends = {r["step"]: r for r in recs if r.get("phase") == "end"}
    begun = [r["step"] for r in recs if r.get("phase") == "begin"]
    final = next((r for r in recs if r.get("phase") == "final"), None)
    out = []
    for r in ends.values():
        if r["status"] in ("wrong", "error", "refused"):
            out.append(f"| {seed} | {r['step']} | {r['status']} | {r.get('op', '')} | "
                       f"{r.get('error', '')[:300].replace('|', '/')} |")
        if r.get("vol_unexplained_mib", 0) > args.vol_slack / MIB:
            out.append(f"| {seed} | {r['step']} | disk space unexplained | {r.get('op', '')} | "
                       f"used {r['vol_used_mib']} MiB, visible {r['vol_visible_mib']}, held unlinked "
                       f"{r['vol_unlinked_mib']} |")
        engine = r["seconds"] - r.get("oracle_seconds", 0.0)
        if engine > args.slow:
            out.append(f"| {seed} | {r['step']} | slow | {r.get('op', '')} | {engine:.1f} s "
                       f"(of {r['seconds']} s with the oracle) |")
    if args.volume:
        if res.get("vol_unexplained_after_exit_mib", 0) > args.vol_slack / MIB or \
                res.get("vol_after_cleanup_mib", 0) > args.vol_slack / MIB:
            out.append(f"| {seed} | exit | disk space kept after exit | killed={res['killed']} | "
                       f"{res['vol_after_exit_mib']} MiB used past the start, "
                       f"{res['vol_unexplained_after_exit_mib']} MiB of it in no visible file; "
                       f"{res['vol_after_cleanup_mib']} MiB after removing the seed's files |")
        if res.get("left_in_backing"):
            out.append(f"| {seed} | exit | files left in the backing directory | killed={res['killed']} | "
                       f"{res['left_in_backing'][:6]} |")
    if final is None and res.get("killed"):
        return out  # killed on purpose: the exit checks above are the test
    if final is None:
        last = begun[-1] if begun else None
        stack = open(os.path.join(args.out, f"{seed}.stack")).read()[-800:] if os.path.exists(
            os.path.join(args.out, f"{seed}.stack")) else ""
        if res["oom"]:
            why = f"OOM kill (cgroup a second before, MiB: {res['last_stat']})"
        elif res["frozen"] or "Timeout" in stack:
            why = "freeze"
        else:
            why = f"crash (return code {res['returncode']})"
        out.append(f"| {seed} | {last} | {why} | step began, never ended | "
                   f"{stack.strip().splitlines()[-1] if stack.strip() else ''} |")
    else:
        if final["tmp_files"]:
            out.append(f"| {seed} | end | temp files left | {final['tmp_files']} files, {final['tmp_mib']} MiB | "
                       f"{final['left'][:5]} |")
        if final["base_anon_mib"] and final["anon_mib"] > final["base_anon_mib"] + args.creep / MIB:
            out.append(f"| {seed} | end | memory creep | anon {final['base_anon_mib']} -> {final['anon_mib']} MiB "
                       f"with nothing alive | |")
    return out


def run(args):
    os.makedirs(args.out, exist_ok=True)
    a, _, b = args.seeds.partition(":")
    seeds = range(int(a), int(b)) if b else [int(a)]
    lines = []
    for seed in seeds:
        res = run_seed(seed, args)
        found = summarize(seed, res, args)
        lines += found
        peak = res["cgroup_peak_mib"]
        print(f"seed {seed}: rc={res['returncode']} oom={res['oom']} cgroup peak={peak} MiB, "
              f"{len(found)} findings", flush=True)
        for f in found:
            print("   ", f, flush=True)
    with open(os.path.join(args.out, "findings.md"), "w") as f:
        f.write(f"Settings: {vars(args)}\n\n| seed | step | kind | op | detail |\n|---|---|---|---|---|\n")
        f.write("\n".join(lines) + "\n")
    failing = [l for l in lines if not (args.refusals_ok and l.split("|")[3].strip() == "refused")]
    return 1 if failing else 0


def repro(args):
    """Replay SEED up to STEP, recording code; print the steps STEP depends on."""
    files = tempfile.mkdtemp()
    rec = []
    seq = Sequence(args.seed, args.n, files, record=rec)
    warnings.simplefilter("ignore")
    pc.set_backing_dir(tempfile.mkdtemp())
    if args.limit:
        pc.set_memory_limit(rss()[0] + args.limit)
    for k in range(args.step + 1):
        try:
            seq.step(k)
        except Exception:
            pass
    # Keep the lines the last step depends on: a line that makes a needed object (`sK = ...`)
    # or changes one (`sK[...] = ...`, `sK += ...`), and, transitively, the objects those name.
    lines = [(st, c, re.match(r"(s\d+)\s*=(?!=)", c)) for st, c in rec]
    names = {f"s{args.step}"} | {n for st, c, _ in lines if st == args.step for n in re.findall(r"\bs\d+\b", c)}
    keep: set[int] = set()
    while True:
        before = len(keep)
        for i, (st, c, made) in enumerate(lines):
            if i in keep or c.startswith("#"):
                continue
            target = made.group(1) if made else (re.match(r"(s\d+)\b", c).group(1) if re.match(r"s\d+\b", c) else None)
            if st == args.step or (target in names and st <= args.step):
                keep.add(i)
                names |= set(re.findall(r"\bs\d+\b", c))
        if len(keep) == before:
            break
    need = {lines[i][0] for i in keep}
    by_step: dict[int, list[str]] = {}
    for i in sorted(keep):
        by_step.setdefault(lines[i][0], []).append(lines[i][1])
    body = [c for s in sorted(need) for c in by_step.get(s, [])]
    print(f"# seed {args.seed}, step {args.step}, n = {args.n}, limit = {args.limit}; inputs in F")
    print("import pycauset as pc\nimport numpy as np")
    print(f"F = {files!r}")
    print("ANON_AT_START = int(next(l for l in open('/proc/self/status')\n"
          "                         if l.startswith('RssAnon')).split()[1]) * 1024")
    if args.limit:
        print(f"pc.set_memory_limit(ANON_AT_START + {args.limit})  # RssAnon of the process after the imports")
    print("\n".join(body))


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "child", "repro"):
        q = sub.add_parser(name)
        q.add_argument("seeds" if name == "run" else "seed", type=str if name == "run" else int)
        if name == "repro":
            q.add_argument("step", type=int)
        q.add_argument("--steps", type=int, default=150)
        q.add_argument("--n", type=int, default=1200)
        q.add_argument("--limit", type=parse_bytes, default=48 * MIB)
        q.add_argument("--cgroup", type=parse_bytes, default=0)
        q.add_argument("--step-timeout", type=int, default=90)
        q.add_argument("--verify-every", type=int, default=10)
        q.add_argument("--slow", type=float, default=30.0)
        q.add_argument("--creep", type=parse_bytes, default=64 * MIB)
        q.add_argument("--stop-on-wrong", action="store_true")
        q.add_argument("--big", action="store_true", help="formula-valued objects of gigabytes (tests/stress/big.py)")
        q.add_argument("--volume", default="", help="put the backing directory and saves on this volume "
                       "(a small one that fills), and account for its used space after every step and exit")
        q.add_argument("--kill-after", default="", help="A:B: SIGKILL each seed after a time drawn in [A, B] s")
        q.add_argument("--vol-slack", type=parse_bytes, default=8 * MIB)
        q.add_argument("--refusals-ok", action="store_true", help="list MemoryError refusals, do not fail on them")
        q.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "pycauset-stress"))
    args = p.parse_args(argv)
    if args.cmd == "run":
        return run(args)
    if args.cmd == "child":
        return child(args)
    return repro(args)


if __name__ == "__main__":
    sys.exit(main())
