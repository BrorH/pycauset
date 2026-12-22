"""Atlas timing pass: speed of PyCauset against NumPy, per cell.

    python -m tests.atlas.timing [op ...] [--tag NAME] [--no-record]
    python -m tests.atlas.timing pairs [--tag NAME] [--no-record]   # the dtype-pair cells only

`--tag windows` writes TIMING_WINDOWS.md / timing_windows.json instead (another machine's run
next to the committed record).

For every cell the correctness atlas reports as `ok` and `fast` (RAM, same-dtype operands,
views plain / T / scaled_float / conj), time the PyCauset operation at a reference size and
NumPy's same operation on the same logical array in the same dtype. Lazy results are
switched off while timing (results are computed, not deferred); input views are built
before that, so they are still views. Best of three runs each.

    speed = numpy_time / pycauset_time      (1.0 = as fast as NumPy; target >= 0.9)

Writes documentation/dev/atlas/TIMING.md (committed) and documentation/dev/atlas/timing.json (scratch). With
operation names, only those are re-timed; their rows replace the old ones in timing.json and
the report covers everything timed so far. The run (the cells timed this time) is also
recorded in the benchmark database (benchmarks/benchdb.py) unless `--no-record` is given.
Not a test: timings depend on the machine. The table is what "fast" means in numbers.

The dtype-pair cells (`PAIR_CELLS`: products whose operands differ in dtype or are packed bits,
integer products, storage-tier scalar operations) are timed by the operation name `pairs` (and in
a full run) into documentation/dev/atlas/TIMING_PAIRS.md, with the peak memory of one call in a
fresh process next to the result's own size: a call that writes an operand out widened shows it
there. They have no gate yet; their table is the before / after of the product work.
"""
from __future__ import annotations

import collections
import gzip
import json
import os
import statistics
import sys
import time
import warnings
import zlib

import pycauset as pc  # before NumPy: one quiet BLAS thread policy (F-096)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "benchmarks"))
from benchdb import Run  # noqa: E402

# Time the computation, not the derived-value cache (a repeated det / sum / norm of the same
# object is served from it). An object's value range stays remembered, as it is by default
# (maintainer, 2026-12-04): an integer operation scans an operand for it once, not on every
# call, and the cells are timed that way. max and min are that scan: they are timed without
# the memory (keep_ranges).
pc._native._set_derived_cache(False)
RANGE_OPS = {"max", "min"}


def keep_ranges(op_name: str) -> None:
    """Value ranges remembered while `op_name` is timed, except for the operations that are
    the range scan itself."""
    pc._native._keep_value_ranges(op_name not in RANGE_OPS)


import numpy as np  # noqa: E402 (after pycauset and its set-up)

from tests.atlas import atlas as A  # noqa: E402 (after pycauset and its set-up)

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "documentation", "dev", "atlas")
N_QUADRATIC = 1024  # O(n^2) operations: 1M elements
N_CUBIC = 384  # O(n^3) operations
VIEWS = ("plain", "T", "scaled_float", "conj")
# The R1 speed gate (documentation/dev/R1.md section 5, maintainer 2026-12-03): for the fast-tier dtypes,
# each operation's median >= 0.9x NumPy and no cell below 0.5x unless excepted here, with the
# reason. Storage-tier dtypes compute through a fast-tier type and have no gate.
STORAGE_TIER = {"uint8", "uint16", "uint32", "uint64", "float16", "complex_float16"}
GATE_MEDIAN, GATE_FLOOR = 0.9, 0.5
_BOOL_PRODUCT = ("NumPy's bool @ bool is a logical OR with an early exit, PyCauset counts (the bool "
                 "arithmetic rule): different results, not comparable times")
GATE_EXCEPTIONS = {("matvec", "bool"): _BOOL_PRODUCT, ("vecmat", "bool"): _BOOL_PRODUCT,
                   ("matmul", "bool"): _BOOL_PRODUCT, ("matrix_power", "bool"): _BOOL_PRODUCT,
                   ("dot", "bool"): _BOOL_PRODUCT}

# On a CPU where NumPy runs AVX-512 loops (its own for integers and comparisons, OpenBLAS's
# for gemv and nrm2), these operations' cells may fall below the floor: the engine's kernels
# are SSE2 / AVX2 in R1 (maintainer, 2026-12-04: accepted; AVX-512 copies come after R1). The
# medians are held there as everywhere. Measured on a Sapphire Rapids Xeon: NumPy's sgemv at
# n = 1024 takes 0.014 ns an element, its int8 max 12 us for 2^20 values.
_AVX512_OPS = {"matvec", "vecmat", "norm"}
_AVX512_NARROW_OPS = {"eq", "ne", "lt", "le", "gt", "ge", "eq_scalar", "ne_scalar", "lt_scalar", "le_scalar",
                      "gt_scalar", "ge_scalar", "invert", "outer", "max", "min", "add"}


def _numpy_has_avx512() -> bool:
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        return False
    return bool(features.get("AVX512F"))


def _avx512_exception(r) -> bool:
    # float32 antisymmetric / antisymmetric: computed densely on purpose (the sign of a quotient
    # by a structural zero, StructureResolver.cpp), both operands written out first; NumPy
    # divides 16 float32 at a time there (0.45 ns an element against 1.26 for float64, whose
    # cells stand at 0.95).
    if r["op"] == "div" and r["dtype"] == "float32" and r["structure"] == "antisymmetric":
        return True
    return r["op"] in _AVX512_OPS or (r["op"] in _AVX512_NARROW_OPS and r["dtype"] in ("int8", "bool"))


SKIP_GROUPS = {"io"}  # export / getitem / save_load: no NumPy operation to compare with
SKIP_OPS = {"qr", "lu"}  # no NumPy value reference in the atlas


def _best(fn, budget=1.0, min_total=0.05, max_reps=100):
    """Best of repeated runs: at least 3, then until `min_total` seconds or `max_reps` runs
    (sub-millisecond operations need many samples on a shared machine: a best-of-3 swung by
    100x between passes). One run longer than `budget` ends the sampling."""
    best, total, reps = float("inf"), 0.0, 0
    while reps < 3 or (total < min_total and reps < max_reps):
        t = time.perf_counter()
        fn()
        dt = time.perf_counter() - t
        best, total, reps = min(best, dt), total + dt, reps + 1
        if dt > budget:
            break
    return best


def _paired(f_np, f_pc, rounds=2):
    """Alternate NumPy and PyCauset rounds so drift (frequency, neighbours) hits both alike."""
    t_np = t_pc = float("inf")
    for _ in range(rounds):
        t_np = min(t_np, _best(f_np))
        t_pc = min(t_pc, _best(f_pc))
    return t_np, t_pc


# Built operands, reused across the views of one cell (the innermost loop). A small LRU: an
# unbounded cache held every 1024 x 1024 operand of the pass (14 GB, OOM-killed).
_OPERANDS: collections.OrderedDict = collections.OrderedDict()
_OPERANDS_MAX = 6


def _sparse_int_values(dtype, shape, seed):
    """Integer linear-algebra operands at timing size: 0/1 with about one 1 per row. Values
    1-4 plus n on the diagonal do not fit int8 / uint8 at n = 384, and A^3 of them overflows
    every integer type below 32 bits (C.3b)."""
    rng = np.random.default_rng(seed)
    n = shape[-1]
    return (rng.random(shape) < 1.0 / n).astype(A.np_dtype(dtype))


def _operand(structure, dtype, view, seed, n, linalg, outer=False):
    A.N = n
    A.W = n - 2
    if structure in ("vector", "unit_vector") and not linalg and not outer:
        A.N = n * n  # vectors: throughput at n^2 elements, not per-call overhead
    key = (structure, dtype, seed, A.N, linalg)
    if key not in _OPERANDS:
        dominant, values = A._dominant, A._values
        if not linalg:  # diagonal dominance (+n) is for linear algebra; it overflows int8 at n = 1024
            A._dominant = lambda a, dtype: a
        elif A.is_int(dtype):  # sparse 0/1 plus 3 I: nonsingular in practice, small powers
            A._values = _sparse_int_values
            A._dominant = lambda a, dtype: (a + 3 * np.eye(a.shape[0], dtype=a.dtype)).astype(a.dtype)
        try:
            if structure == "vector":  # reference() draws N x N first: draw the vector directly
                a = A._values(dtype, (A.N,), seed)
            elif structure == "unit_vector":
                a = np.zeros(A.N, dtype=A.np_dtype(dtype))
                a[seed % A.N] = 1
            else:
                a = A.reference(structure, dtype, seed)
        finally:
            A._dominant, A._values = dominant, values
        _OPERANDS[key] = (_build_fast(structure, dtype, a, seed), a)
        while len(_OPERANDS) > _OPERANDS_MAX:
            _OPERANDS.popitem(last=False)
    _OPERANDS.move_to_end(key)
    m, a = _OPERANDS[key]
    pc._native._set_lazy(True)  # views are built as views
    v = A.VIEWS[view][0](m)
    vdt = A._pc_dtype_of(v)
    return v, A.view_reference(view, a, vdt), vdt


def _build_fast(structure, dtype, a, seed):
    """A.build, with structured classes filled natively (n^2 Python setitems cost minutes)."""
    cls = {"triangular": lambda n: pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True),
           "strict_triangular": lambda n: pc.TriangularMatrix(n, dtype=dtype, has_diagonal=False),
           "diagonal": lambda n: pc.DiagonalMatrix(n, dtype=dtype),
           "symmetric": lambda n: pc.SymmetricMatrix(n, dtype=dtype),
           "antisymmetric": lambda n: pc.AntiSymmetricMatrix(n, dtype=dtype),
           "hermitian": lambda n: pc.HermitianMatrix(n, dtype=dtype),
           "skew_hermitian": lambda n: pc.SkewHermitianMatrix(n, dtype=dtype)}.get(structure)
    if cls is None:
        return A.build(structure, dtype, a, seed)
    try:
        m = cls(a.shape[0])
    except Exception as e:  # noqa: BLE001 - the structure x dtype is not offered
        raise A.Unavailable(str(e)) from None
    pc._native._debug_fill(m, np.asarray(a, dtype=np.complex128))
    return m


def cell_inputs(name, structure, dtype, view):
    """A cell's size, PyCauset operands (x, y: views built lazily) and NumPy references (a, b),
    with the atlas's vector and right-hand side set up for it (y, b are None for one operand)."""
    op = A.OP_BY_NAME[name]
    n = N_QUADRATIC if op.o_n2 else N_CUBIC
    if name == "kron":  # an n x n pair is an n^4 result: 32 x 32 operands, a 1024 x 1024 result
        n = 32
    seed = zlib.crc32("/".join((name, dtype, structure)).encode()) % 1000
    outer = name == "outer"  # an n^2-element vector pair is an n^4 result
    x, a, xdt = _operand(structure, dtype, view, seed, n, op.linalg, outer)
    y, b, _ = (_operand(structure, dtype, view, seed + 1, n, op.linalg, outer)
               if op.arity == 2 else (None, None, ""))
    vref = A._values(xdt if xdt in A.DTYPES else "float64", (a.shape[-1],), seed + 7)
    A.DT[0] = xdt
    A.VEC[x.dtype] = pc.vector(vref, dtype=xdt) if xdt in A.DTYPES else None
    A.VEC_REF[xdt] = vref
    rhs = np.linspace(-1, 1, a.shape[0])
    A.RHS[0], A.RHS_REF[0] = pc.vector(rhs), rhs
    return n, x, y, a, b


def _rss_mb() -> int:
    """Current resident memory (MB): the progress line shows leaks before the OOM killer does."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def _previously_fast() -> set[str]:
    with gzip.open(os.path.join(OUT, "atlas.json.gz"), "rt") as f:
        snap = json.load(f)
    return {k for k, v in snap.items() if v == "ok fast"}


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--peak-cell"]:
        return _peak_cell(int(argv[1]))
    tag = ""
    if "--tag" in argv:
        i = argv.index("--tag")
        tag = "_" + argv[i + 1].lower()
        del argv[i:i + 2]
    record = "--no-record" not in argv
    argv = [x for x in argv if x != "--no-record"]
    only = set(argv)
    pairs_only = only == {"pairs"}
    fast = set() if pairs_only else _previously_fast()
    cells = [c for c in A.enumerate_cells(storages=("ram",))
             if c.key() in fast and c.view in VIEWS and not c.dtype2 and not c.structure2
             and (not only or c.op in only)
             and A.OP_BY_NAME[c.op].group not in SKIP_GROUPS and c.op not in SKIP_OPS
             and not (c.view == "conj" and A.kind(c.dtype) != "c")] if not pairs_only else []
    rows = []
    t0 = time.time()
    lazy_before = pc._native._get_lazy() if hasattr(pc._native, "_get_lazy") else True
    for i, c in enumerate(cells):
        op = A.OP_BY_NAME[c.op]
        n = 32 if c.op == "kron" else N_QUADRATIC if op.o_n2 else N_CUBIC
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, x, y, a, b = cell_inputs(c.op, c.structure, c.dtype, c.view)
                pc._native._set_lazy(False)  # time the work, not a deferred result
                try:
                    with np.errstate(all="ignore"):
                        op.ref(a, b)
                except TypeError:  # NumPy has no such operation (bool - bool): nothing to compare
                    rows.append(dict(key=c.key(), op=c.op, dtype=c.dtype, structure=c.structure,
                                     view=c.view, n=n, no_numpy=True))
                    continue

                def run_np():
                    with np.errstate(all="ignore"):
                        op.ref(a, b)

                keep_ranges(c.op)
                t_np, t_pc = _paired(run_np, lambda: op.run(x, y))
        except Exception as e:  # noqa: BLE001 - reported, never silent
            rows.append(dict(key=c.key(), op=c.op, dtype=c.dtype, structure=c.structure, view=c.view,
                             n=n, error=f"{type(e).__name__}: {str(e)[:120]}"))
            continue
        finally:
            pc._native._set_lazy(lazy_before)
        rows.append(dict(key=c.key(), op=c.op, dtype=c.dtype, structure=c.structure, view=c.view, n=n,
                         t_pc=t_pc, t_np=t_np, speed=t_np / t_pc if t_pc > 0 else float("inf")))
        if i % 100 == 0:
            print(f"{i}/{len(cells)} {time.time() - t0:.0f}s rss {_rss_mb()} MB {c.key()}", file=sys.stderr, flush=True)
    if not only or "pairs" in only:
        pairs(tag, record)
    if pairs_only:
        return
    A.N = 16
    A.W = 14
    overhead = _call_overhead()
    path = os.path.join(OUT, f"timing{tag}.json")
    if only and os.path.exists(path):  # a subset run replaces its operations' rows, keeps the rest
        with open(path) as f:
            rows = [r for r in json.load(f) if r["op"] not in only] + rows
    with open(path, "w") as f:
        json.dump(rows, f, separators=(",", ":"))
    with open(os.path.join(OUT, f"TIMING{tag.upper()}.md"), "w", encoding="utf-8") as f:
        f.write(render(rows, overhead))
    rec = Run("atlas_timing", record=record, settings={"n_quadratic": N_QUADRATIC, "n_cubic": N_CUBIC,
                                                       "tag": tag.lstrip("_") or None})
    for r in rows:
        if "speed" in r and (not only or r["op"] in only):
            p = {"dtype": r["dtype"], "structure": r["structure"], "view": r["view"], "n": r["n"]}
            rec.add(r["op"], r["t_pc"], group="atlas", params={"impl": "pycauset", **p})
            rec.add(r["op"], r["t_np"], group="atlas", params={"impl": "numpy", **p})
    rec.save()
    ok = [r for r in rows if "speed" in r]
    print(f"{len(ok)} timed, {sum(r['speed'] < 0.9 for r in ok)} below 0.9x NumPy, "
          f"{sum('no_numpy' in r for r in rows)} without a NumPy equivalent, {sum('error' in r for r in rows)} errors")


def _call_overhead() -> dict:
    """Per-call cost on 4-element operands (microseconds): the Python and binding layers."""
    x, a = pc.vector(np.ones(4)), np.ones(4)
    m, b = pc.matrix(np.ones((2, 2))), np.ones((2, 2))
    out = {}
    for name, f_pc, f_np in [("vector + vector", lambda: x + x, lambda: a + a),
                             ("matrix + matrix", lambda: m + m, lambda: b + b),
                             ("matrix @ matrix", lambda: m @ m, lambda: b @ b),
                             ("matrix * 2.0", lambda: m * 2.0, lambda: b * 2.0),
                             ("norm(vector)", lambda: pc.norm(x), lambda: np.linalg.norm(a))]:
        reps = 2000
        t_pc = min(_loop(f_pc, reps) for _ in range(3)) / reps * 1e6
        t_np = min(_loop(f_np, reps) for _ in range(3)) / reps * 1e6
        out[name] = (t_pc, t_np)
    return out


def _loop(f, reps):
    t = time.perf_counter()
    for _ in range(reps):
        f()
    return time.perf_counter() - t


# --- dtype-pair cells ------------------------------------------------------------------------
# (op, left, right, n): left / right are (dtype, structure); structure "dense", "causal" (a bit
# triangle, pc.causal_matrix) or, for the right operand of matvec, "vector"; scalar operations take
# a Python number as the right operand. Sizes are large enough for a whole-operand copy to show.
N_PAIR_MATMUL, N_PAIR_MATVEC, N_PAIR_EIG, N_PAIR_CLOSURE = 1000, 3000, 2000, 4000
PAIR_CELLS = (
    [("matmul", ("bool", s), (d, "dense"), N_PAIR_MATMUL)
     for s in ("dense", "causal") for d in ("float64", "float32", "int8", "complex128")]
    + [("matmul", (a, "dense"), (b, "dense"), N_PAIR_MATMUL)
       for a, b in (("int8", "int8"), ("int16", "int16"), ("uint8", "uint8"), ("int8", "float32"),
                    ("float32", "float64"), ("float16", "float16"), ("float64", "complex128"),
                    ("float32", "complex64"))]
    + [("matvec", (a, s), (b, "vector"), N_PAIR_MATVEC)
       for a, s, b in (("int8", "dense", "float64"), ("int16", "dense", "float64"), ("int8", "dense", "float32"),
                       ("float16", "dense", "float32"), ("float64", "dense", "float32"),
                       ("float64", "dense", "complex128"), ("float32", "dense", "complex128"),
                       ("bool", "dense", "float64"), ("bool", "causal", "float64"), ("bool", "causal", "complex128"))]
    + [("scalar_mul", ("uint8", "dense"), 0.5, N_PAIR_MATVEC), ("scalar_mul", ("uint16", "dense"), 0.5, N_PAIR_MATVEC),
       ("scalar_mul", ("uint32", "dense"), 1.5, N_PAIR_MATVEC), ("scalar_add", ("uint64", "dense"), 1, N_PAIR_MATVEC)]
    + [("eigvalsh_k4", ("int8", "dense"), None, N_PAIR_EIG)]
    + [("closure_matmul", (d, s), (x, "thin4"), N_PAIR_CLOSURE)
       for d, s in (("complex128", "iD"), ("float64", "D")) for x in ("float64", "complex128")]
)


def _pair_values(dtype, n, seed, structure="dense"):
    rng = np.random.default_rng(seed)
    if structure == "vector":
        shape = (n,)
    else:
        shape = (n, n)
    if dtype == "bool":
        a = rng.random(shape) < 0.5
    elif A.kind(dtype) in "iu":
        info = np.iinfo(A.np_dtype(dtype))
        a = rng.integers(max(info.min, -127), min(info.max, 127) + 1, size=shape).astype(A.np_dtype(dtype))
    else:
        a = rng.standard_normal(shape)
        if A.kind(dtype) == "c":
            a = a + 1j * rng.standard_normal(shape)
        a = a.astype(A.np_dtype(dtype))
    if structure == "causal":
        a = np.triu(a, 1)
    return a


def _pair_build(dtype, structure, a):
    if structure == "causal":
        return pc.causal_matrix(a)
    if structure == "vector":
        return pc.vector(a, dtype=dtype)
    return pc.matrix(a, dtype=dtype)


def _status_kb(field):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    raise OSError(field)


def _peak_mb(i):
    """The rise of peak resident memory over the first call of cell `i`, its result included, in a
    fresh process (in this one, freed blocks of earlier cells would serve the call's temporaries
    unseen). None where the kernel offers no resettable peak (not Linux)."""
    if not os.path.exists("/proc/self/clear_refs"):
        return None
    import subprocess

    out = subprocess.run([sys.executable, "-m", "tests.atlas.timing", "--peak-cell", str(i)], capture_output=True,
                         text=True, cwd=os.path.join(os.path.dirname(__file__), "..", ".."), env=os.environ)
    try:
        return float(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def _peak_cell(i):
    import ctypes

    op, left, right, n = PAIR_CELLS[i]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f_pc = pair_cell(op, left, right, n)[0]
        pc._native._set_lazy(False)
        keep_ranges(op)
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        before = _status_kb("VmRSS")
        r = f_pc()
        print((_status_kb("VmHWM") - before) / 1024)
        del r


def _nbytes_mb(r) -> float:
    if isinstance(r, (int, float, complex)):
        return 0.0
    shape = r.shape if hasattr(r, "shape") else (len(r),)
    size = int(np.prod(shape))
    dt = str(r.dtype)
    return size * (1 / 8 if dt == "bool" else np.dtype(A.np_dtype(dt)).itemsize) / 2**20


def pair_cell(op, left, right, n, seed=0):
    """(run_pycauset, run_reference, reference name, dtype label, structure label) for one cell."""
    (dl, sl) = left
    if op == "closure_matmul":  # a lazy closure (iD, D = (C - C^T) / 2) times a thin n x 4 X
        c = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1)
        m = pc.pauli_jordan(c) if sl == "iD" else 0.5 * (c.C - c.C.T)
        a = pc.to_numpy(m)
        b = _pair_values(right[0], n, seed + 1, "vector")[:, None] * np.ones(4)
        y = pc.matrix(b)
        return (lambda: m @ y, lambda: a @ b, "numpy", f"{dl}x{right[0]}", f"{sl} @ (n x 4)")
    a = _pair_values(dl, n, seed, sl)
    x = _pair_build(dl, sl, a)
    if op == "eigvalsh_k4":  # no NumPy top-k: the same call on float64 storage is the reference
        a = a + a.T.astype(a.dtype) if A.kind(dl) != "b" else a
        x = _pair_build(dl, sl, (a // 2).astype(a.dtype))
        x64 = _pair_build("float64", sl, (a // 2).astype(np.float64))
        return (lambda: pc.eigvalsh(x, k=4), lambda: pc.eigvalsh(x64, k=4), "float64 storage", dl, sl)
    if op.startswith("scalar_"):
        f = (lambda u, v: u * v) if op == "scalar_mul" else (lambda u, v: u + v)
        return (lambda: f(x, right), lambda: f(a, right), "numpy", f"{dl}x{type(right).__name__}", sl)
    (dr, sr) = right
    b = _pair_values(dr, n, seed + 1, sr)
    y = _pair_build(dr, sr, b)
    return (lambda: x @ y, lambda: a @ b, "numpy", f"{dl}x{dr}", sl)


def pairs(tag, record):
    """Time the dtype-pair cells; write TIMING_PAIRS.md and record the run."""
    rows = []
    lazy_before = pc._native._get_lazy() if hasattr(pc._native, "_get_lazy") else True
    for i, (op, left, right, n) in enumerate(PAIR_CELLS):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f_pc, f_ref, ref, dtype, structure = pair_cell(op, left, right, n)
                pc._native._set_lazy(False)
                keep_ranges(op)
                r = f_pc()
                peak = _peak_mb(i)
                with np.errstate(all="ignore"):
                    t_ref, t_pc = _paired(f_ref, f_pc, rounds=1)
        except Exception as e:  # noqa: BLE001 - reported, never silent
            rows.append(dict(key=f"{op}/{left}/{right}", op=op, dtype=str(left), structure="", n=n,
                             error=f"{type(e).__name__}: {str(e)[:120]}"))
            continue
        finally:
            pc._native._set_lazy(lazy_before)
        rows.append(dict(key=f"{op}/{dtype}/{structure}", op=op, dtype=dtype, structure=structure, n=n,
                         t_pc=t_pc, t_ref=t_ref, ref=ref, result_dtype=str(getattr(r, "dtype", type(r).__name__)),
                         peak_mb=peak, result_mb=_nbytes_mb(r)))
        print(f"pairs: {rows[-1]['key']} {t_pc * 1e3:.1f} ms", file=sys.stderr, flush=True)
    with open(os.path.join(OUT, f"timing_pairs{tag}.json"), "w") as f:
        json.dump(rows, f, separators=(",", ":"))
    with open(os.path.join(OUT, f"TIMING_PAIRS{tag.upper()}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(_render_pairs(rows)) + "\n")
    rec = Run("atlas_timing_pairs", record=record, settings={"tag": tag.lstrip("_") or None})
    for r in rows:
        if "t_pc" in r:
            p = {"dtype": r["dtype"], "structure": r["structure"], "n": r["n"]}
            rec.add(r["op"], r["t_pc"], group="atlas_pairs", params={"impl": "pycauset", **p},
                    peak_mb=r["peak_mb"], result_mb=r["result_mb"])
            rec.add(r["op"], r["t_ref"], group="atlas_pairs", params={"impl": r["ref"].replace(" ", "_"), **p})
    rec.save()


def _render_pairs(rows) -> list[str]:
    if not rows:
        return []
    out = ["# Atlas timing: dtype pairs (generated)", "",
           "Generated by `python -m tests.atlas.timing pairs`. Do not edit. Machine-dependent. No gate yet.", "",
           "Products whose operands differ in dtype or are packed bits, integer products and storage-tier "
           "scalar operations (`PAIR_CELLS`). speed = reference time / PyCauset time; the reference is NumPy "
           "on the same arrays (its own promotion), or the same PyCauset call on float64 storage where NumPy "
           "has no such operation. peak+ is the rise of peak memory over one call, its result included: well "
           "above the result's size, the call wrote an operand out.", "",
           "| op | dtypes | structure | n | result | PyCauset ms | reference ms | speed | peak+ MB | result MB |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            out.append(f"| {r['op']} | {r['dtype']} | | {r['n']} | error: {r['error']} | | | | | |")
            continue
        peak = "" if r.get("peak_mb") is None else f"{r['peak_mb']:.0f}"
        out.append(f"| {r['op']} | {r['dtype']} | {r['structure']} | {r['n']} | {r['result_dtype']} | "
                   f"{r['t_pc'] * 1e3:.1f} | {r['t_ref'] * 1e3:.1f} ({r['ref']}) | {r['t_ref'] / r['t_pc']:.2f} | "
                   f"{peak} | {r['result_mb']:.1f} |")
    return out


def _gate(ok) -> list[str]:
    """The R1 speed gate over the fast-tier cells: per operation, and the cells below the floor."""
    fast = [r for r in ok if r["dtype"] not in STORAGE_TIER]
    by_op = collections.defaultdict(list)
    for r in fast:
        by_op[r["op"]].append(r)
    low = [r for r in fast if r["speed"] < GATE_FLOOR and (r["op"], r["dtype"]) not in GATE_EXCEPTIONS]
    avx512 = [r for r in low if _avx512_exception(r)] if _numpy_has_avx512() else []
    low = [r for r in low if r not in avx512]
    failing = [op for op, rs in by_op.items() if statistics.median(r["speed"] for r in rs) < GATE_MEDIAN]
    out = ["## R1 speed gate (fast-tier dtypes)", "",
           f"Each operation's median >= {GATE_MEDIAN}x NumPy, and no cell below {GATE_FLOOR}x outside the "
           f"written exceptions (`GATE_EXCEPTIONS` in tests/atlas/timing.py). Storage-tier dtypes "
           f"({', '.join(sorted(STORAGE_TIER))}) have no gate.", "",
           f"**{'PASS' if not failing and not low else 'FAIL'}**: {len(failing)} operations below the median, "
           f"{len(low)} cells below the floor ({len(fast)} fast-tier cells timed).", "",
           "| op | fast-tier cells | median | cells < " + f"{GATE_FLOOR}" + " | gate |", "|---|---|---|---|---|"]
    for op, rs in sorted(by_op.items(), key=lambda kv: statistics.median(r["speed"] for r in kv[1])):
        med = statistics.median(r["speed"] for r in rs)
        n_low = sum(r in low for r in rs)
        verdict = "ok" if med >= GATE_MEDIAN and not n_low else "FAIL"
        out.append(f"| {op} | {len(rs)} | {med:.2f} | {n_low} | {verdict} |")
    if low:
        out += ["", f"Cells below {GATE_FLOOR}x (the work list):", "",
                "| cell | PyCauset ms | NumPy ms | speed |", "|---|---|---|---|"]
        out += [f"| {r['key']} | {r['t_pc'] * 1e3:.3f} | {r['t_np'] * 1e3:.3f} | {r['speed']:.2f} |"
                for r in sorted(low, key=lambda r: r["speed"])]
    out += ["", "Exceptions:", ""]
    out += [f"* {op} / {dt}: {why}" for (op, dt), why in sorted(GATE_EXCEPTIONS.items())] + [""]
    if _numpy_has_avx512():
        out += [f"* This CPU has AVX-512 and NumPy uses it: {len(avx512)} cells below {GATE_FLOOR}x are excepted "
                f"(matrix-vector products and norms; comparisons, `invert`, `outer`, `max` / `min`, `add` of "
                f"int8 and bool). PyCauset's kernels are SSE2 / AVX2 in R1; the medians hold.", ""]
        by = collections.Counter((r["op"], r["dtype"]) for r in avx512)
        out += ["  " + ", ".join(f"{op} {dt} ({n})" for (op, dt), n in sorted(by.items())), ""]
    return out


def render(rows, overhead=None) -> str:
    ok = [r for r in rows if "speed" in r]
    out = ["# Atlas timing (generated)", "",
           "Generated by `python -m tests.atlas.timing`; design in `documentation/dev/design/ATLAS.md` §3. "
           "Do not edit. Machine-dependent: compare runs on the same machine.", "",
           f"speed = NumPy time / PyCauset time on the same logical data and dtype (1.0 = parity, "
           f"target ≥ 0.9). Sizes: n = {N_QUADRATIC} for O(n²) operations, n = {N_CUBIC} for O(n³). "
           f"Cells: the atlas's `fast` cells, RAM, views {', '.join(VIEWS)}. Every call computes its result "
           f"(the derived-value cache is off); an operand's value range stays remembered, as by default, so an "
           f"integer operation's one-time scan of new data is not in its time (documentation/guides/Value "
           f"Bounds.md). max and min are that scan and are timed without the memory.", "",
           f"{len(ok)} cells timed; {sum(r['speed'] < 0.9 for r in ok)} below 0.9; "
           f"{sum('no_numpy' in r for r in rows)} without a NumPy equivalent (e.g. bool - bool); "
           f"{sum('error' in r for r in rows)} errors.", "",
           ] + _gate(ok) + [
           "## Per operation (all dtypes)", "",
           "| op | cells | median speed | worst | below 0.9 |", "|---|---|---|---|---|"]
    by_op = collections.defaultdict(list)
    for r in ok:
        by_op[r["op"]].append(r)
    for op, rs in sorted(by_op.items(), key=lambda kv: statistics.median(r["speed"] for r in kv[1])):
        sp = [r["speed"] for r in rs]
        worst = min(rs, key=lambda r: r["speed"])
        out.append(f"| {op} | {len(rs)} | {statistics.median(sp):.2f} | {worst['speed']:.2f} "
                   f"({worst['dtype']} {worst['structure']} {worst['view']}) | {sum(s < 0.9 for s in sp)} |")
    out += [
        "",
        "## Per dtype (all operations)",
        "",
        "| dtype | cells | median speed | below 0.9 |",
        "|---|---|---|---|",
    ]
    by_dt = collections.defaultdict(list)
    for r in ok:
        by_dt[r["dtype"]].append(r["speed"])
    for dt in A.DTYPES:
        if dt in by_dt:
            sp = by_dt[dt]
            out.append(f"| {dt} | {len(sp)} | {statistics.median(sp):.2f} | {sum(s < 0.9 for s in sp)} |")
    out += ["", "## Slowest 60 cells", "", "| cell | n | PyCauset ms | NumPy ms | speed |", "|---|---|---|---|---|"]
    for r in sorted(ok, key=lambda r: r["speed"])[:60]:
        out.append(f"| {r['key']} | {r['n']} | {r['t_pc'] * 1e3:.2f} | {r['t_np'] * 1e3:.2f} | {r['speed']:.2f} |")
    if overhead:
        out += [
            "",
            "## Per-call overhead (4-element operands)",
            "",
            "| call | PyCauset µs | NumPy µs |",
            "|---|---|---|",
        ]
        out += [f"| {k} | {v[0]:.1f} | {v[1]:.1f} |" for k, v in overhead.items()]
    errs = [r for r in rows if "error" in r]
    if errs:
        out += ["", "## Timing errors (fix the harness or the engine)", ""]
        out += [f"* {r['key']}: {r['error']}" for r in errs[:80]]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
