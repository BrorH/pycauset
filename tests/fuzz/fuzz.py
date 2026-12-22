"""Differential fuzzing against NumPy: random cases of every public operation, run nightly.

    python -m tests.fuzz.fuzz --minutes 30 [--seed S] [--out DIR]   # a run (CI: fuzz.yml)
    python -m tests.fuzz.fuzz --repro S/I                            # case I of seed S, verbose

A *case* is one atlas cell (tests/atlas/atlas.py: operation x dtype x structure x view x storage)
drawn at random, with what the atlas keeps fixed drawn too: the matrix side n (6 to 260), the
seed of the values, a value profile (the atlas's small values, full-range integers and
wide-magnitude floats, or those with nan / inf / 0 mixed in for element-wise operations), a
second operand of another dtype or structure. The atlas's own oracle checks each case (`_run_cell`: values, result kind,
resolver dtype), so a finding here means what an atlas finding means.

The operations are not listed here. They are the atlas's OPS plus what the Python layer
declares: every element-wise function of `ufuncs.FUNCTIONS` (checked for NumPy's result dtype
too) and every NumPy ufunc it answers as an operator (`ufuncs._OPERATORS`,
`_UNARY_OPERATORS`), each with a matrix and with a scalar on either side, and every public
function the atlas does not call that shares NumPy's name and call (`pc.diag`, `pc.cond`, ...).
A function declared or named so is fuzzed the next night.

Cases run in a worker process; a case that crashes it or runs past `--case-timeout` is a
finding too, and the run goes on with the next case. A case is fully determined by
(seed, index), so `--repro` replays it anywhere.

Findings (DIR/findings.json, DIR/summary.md): a wrong value or dtype, an oracle error, a crash,
a hang, and a raise in a small-values case whose atlas cell (n = 16) is correct in the committed
snapshot. An element-wise case that is right once the zeros of NumPy's operands take the signs
PyCauset's view gives them is counted as "signed zero" and not reported (branch cuts, division by
a signed zero). Cases wrong only at nan / inf results are filed together (NONFINITE): one
question, C99's complex infinities against NumPy's, not one per operation. A raise in a cell
the atlas lists as unsupported is counted, not reported.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import random
import subprocess
import sys
import threading
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from queue import Empty, Queue

import pycauset as pc  # before NumPy, as the atlas imports them
from pycauset._internal.api import ufuncs

import numpy as np

from tests.atlas import atlas as A

# complex32 (complex_float16) is shelved (documentation/dev/design/OPERATOR_LAYER.md): not grown,
# not fuzzed.
DTYPES = [d for d in A.DTYPES if d != "complex_float16"]
MATRICES = [s for s in A.STRUCTURES if s not in ("vector", "unit_vector")]
ELEMENTWISE = ("elementwise", "compare", "bitwise", "zip", "map")
PAIR_GROUPS = ("product", *ELEMENTWISE)
PROFILES = ("small", "wide", "special")
# One finding for every operation: NumPy's complex infinities (C99 Annex G: (inf + 0j) * 2 is
# inf + nan j there) against PyCauset's, one question for the maintainer, not one per operation.
NONFINITE = "wrong only at nan / inf results"
SCALARS = (2, -3, 0.5, 1j)
FLOAT_VIEWS = ("scaled_float", "conj_cscale", "rect_T_scaled")  # integer operands read as floats
SNAPSHOT = os.path.join(os.path.dirname(__file__), "..", "..", "documentation", "dev", "atlas", "atlas.json.gz")


# --------------------------------------------------------------------------- operations

_DTYPE_SEEN = [""]  # the operand's dtype in the last map call (its NumPy result dtype is checked)


def _map_op(name: str) -> A.Op:
    f = getattr(np, name)

    def run(x, y):
        _DTYPE_SEEN[0] = str(x.dtype)
        return f(x)

    return A.Op(f"np.{name}", "map", run, lambda a, b: f(a), vector=True, compare="own")


def _ufunc_ops(name: str, group: str) -> list[A.Op]:
    f = getattr(np, name)
    ops = [A.Op(f"np.{name}", group, lambda x, y: f(x, y), lambda a, b: f(a, b), 2, vector=group != "product",
                o_n2=group != "product")]
    if group == "product":
        return ops
    for s in SCALARS:
        ops.append(A.Op(f"np.{name}(x,{s})", group, lambda x, y, s=s: f(x, s), lambda a, b, s=s: f(a, s), vector=True))
        ops.append(A.Op(f"np.{name}({s},x)", group, lambda x, y, s=s: f(s, x), lambda a, b, s=s: f(s, a), vector=True))
    return ops


def _group(name: str) -> str:
    if name in ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal"):
        return "compare"
    if name.startswith("bitwise_") or name.endswith("_shift"):
        return "bitwise"
    return "product" if name == "matmul" else "zip"


def operations() -> dict[str, A.Op]:
    """Every operation the fuzzer draws from, by name (sorted: the same draws on every machine)."""
    ops = {o.name: o for o in A.OPS}
    for name in ufuncs.FUNCTIONS:
        ops[f"np.{name}"] = _map_op(name)
    for name in ufuncs._UNARY_OPERATORS:
        f = getattr(np, name)
        ops[f"np.{name}"] = A.Op(f"np.{name}", "elementwise", lambda x, y, f=f: f(x), lambda a, b, f=f: f(a),
                                 vector=True)
    for name in ufuncs._OPERATORS:
        if name == "divide" and np.divide is np.true_divide:
            continue  # the same ufunc as true_divide
        for op in _ufunc_ops(name, _group(name)):
            ops[op.name] = op
    ops.update(_numpy_twins())
    return dict(sorted(ops.items()))


def _numpy_twins() -> dict[str, A.Op]:
    """Public functions the atlas does not call that share NumPy's name and call (`pc.diag`,
    `pc.cond`, `pc.vecdot`, ...): one or two required arguments, and NumPy's twin taking that many
    arrays and giving one array or number (a tuple of factors needs its own invariant: the atlas's)."""
    import inspect

    atlas_source = inspect.getsource(A)
    out = {}
    for name in pc.__all__:
        f, twin = getattr(pc, name, None), getattr(np, name, None) or getattr(np.linalg, name, None)
        declared = name in ufuncs.FUNCTIONS or name in ufuncs.ALIASES  # fuzzed as np.<name> above
        if twin is None or declared or not inspect.isfunction(f) or f"pc.{name}(" in atlas_source:
            continue
        params = inspect.signature(f).parameters.values()
        arity = sum(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params)
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sample = twin(*[np.eye(4) + 1] * arity) if arity in (1, 2) else None
        except Exception:  # noqa: BLE001 - a constructor (np.zeros(shape)) or another call
            continue
        if sample is None or isinstance(sample, tuple):
            continue
        linalg = getattr(np.linalg, name, None) is twin
        # Group "twin": what it computes is not known here (a product, a reduction), so small
        # values and wide integers only, as for products; NumPy's linear algebra takes matrices.
        out[f"pc.{name}"] = A.Op(f"pc.{name}", "linalg" if linalg else "twin",
                                 (lambda x, y, f=f: f(x)) if arity == 1 else (lambda x, y, f=f: f(x, y)),
                                 (lambda a, b, t=twin: t(a)) if arity == 1 else (lambda a, b, t=twin: t(a, b)),
                                 arity, vector=not linalg, linalg=linalg, o_n2=not linalg)
    return out


OPERATIONS = operations()


# --------------------------------------------------------------------------- cases

@dataclass
class Case:
    seed: int
    index: int
    op: str
    dtype: str
    structure: str
    view: str
    storage: str
    n: int
    profile: str
    dtype2: str = ""
    structure2: str = ""

    def cell(self) -> A.Cell:
        return A.Cell(self.op, self.dtype, self.structure, self.view, self.storage, self.dtype2, self.structure2)

    def signature(self, finding: str) -> str:
        """What findings are grouped by (and an issue is filed for): the operation and the kind,
        or the kind alone for NONFINITE (one question across the operations)."""
        return finding if finding == NONFINITE else f"{self.op}: {finding}"


def _side(r: random.Random, op: A.Op, structure: str) -> int:
    u = r.random()
    n = r.randint(6, 40) if u < 0.7 else r.randint(41, 129) if u < 0.95 else r.randint(130, 260)
    if op.linalg or op.group == "linalg":
        # Up to 20: past it a single-precision determinant overflows and 0 / 1 matrices grow too
        # ill-conditioned for the oracle's tolerance.
        n = min(n, 20)
    if op.name == "kron":
        # An n^4 result (and NumPy's oracle beside it): n = 260 is 36 GB, past a CI runner's
        # memory (the runner was killed: PR 357's fuzz job). Up to 24: 330,000 elements.
        n = min(n, 24)
    if op.linalg and n % 2 and structure in ("antisymmetric", "skew_hermitian"):
        n += 1  # odd antisymmetric matrices are singular
    return n


def draw(seed: int, index: int) -> Case:
    r = random.Random(f"{seed}/{index}")
    names = list(OPERATIONS)
    while True:
        op = OPERATIONS[r.choice(names)]
        dtype, structure, view = r.choice(DTYPES), r.choice(A.STRUCTURES), r.choice(list(A.VIEWS))
        if structure in ("causal", "c_plus_ct"):
            dtype = "bool"  # bit-packed causal matrices (and C + C^T from one) hold bits only
        if not A.applicable(op, dtype, structure, view):
            continue
        if (op.linalg or op.group == "linalg") and structure in ("strict_triangular", "causal"):
            continue  # singular: a pseudo-inverse's cutoff decides the answer (the atlas has these)
        # nan and inf only where every element is computed: a product or a reduction skips a
        # structural zero (0 * inf is nan in NumPy's dense product, documented as a difference).
        # Wide floats only element-wise too: a sum of values over six decades cancels below the
        # oracle's tolerance (relative to the result); wide integers are exact, unless a view
        # makes them floats.
        profiles = ("small",) if op.linalg or op.group == "linalg" else PROFILES if op.group in ELEMENTWISE \
            else PROFILES[:2] if A.is_int(dtype) and view not in FLOAT_VIEWS else PROFILES[:1]
        case = Case(seed, index, op.name, dtype, structure, view, "file" if r.random() < 0.15 else "ram",
                    _side(r, op, structure), r.choice(profiles))
        if op.arity == 2 and op.group in PAIR_GROUPS and view == "plain":
            if r.random() < 0.3:
                case.dtype2 = r.choice([d for d in DTYPES if d != dtype])
            if structure in MATRICES and case.profile != "special" and r.random() < 0.3:
                # (Not with nan / inf: one operand's structural zeros are skipped, never 0 * inf.)
                case.structure2 = r.choice([s for s in MATRICES if s != structure])
        return case


# --------------------------------------------------------------------------- values

_ATLAS_VALUES = A._values


def _wide_values(dtype: str, shape, seed: int, special: bool) -> np.ndarray:
    """Full-range integers, floats over six decades (nan, inf and 0 mixed in if `special`)."""
    rng = np.random.default_rng(seed)
    small = _ATLAS_VALUES(dtype, shape, seed + 1)
    if dtype == "bool":
        return small
    if A.is_int(dtype):
        info = np.iinfo(A.np_dtype(dtype))
        big = rng.integers(int(info.min), int(info.max), size=shape, endpoint=True, dtype=A.np_dtype(dtype))
        return np.where(rng.random(shape) < 0.5, big, small - (0 if info.min == 0 else 2)).astype(small.dtype)
    top = 2.0 if dtype in ("float16", "complex_float16") else 3.0
    def part():
        x = rng.standard_normal(shape) * 10.0 ** rng.uniform(-3, top, size=shape)
        if special:
            pick = rng.random(shape)
            x = np.where(pick < 0.04, np.nan, np.where(pick < 0.07, np.inf, np.where(pick < 0.10, -np.inf,
                         np.where(pick < 0.20, 0.0, x))))
        return x
    if A.kind(dtype) != "c":
        return part().astype(A.np_dtype(dtype))
    x = np.empty(shape, A.np_dtype(dtype))
    x.real, x.imag = part(), part()  # (re + 1j * im would turn an infinite im into a nan re)
    return x


@contextlib.contextmanager
def atlas_set_to(case: Case):
    """The atlas with this case's side and value profile (its module-level N, W and _values)."""
    saved = A.N, A.W, A._values
    A.N, A.W = case.n, case.n - 2
    if case.profile != "small":
        A._values = lambda dtype, shape, seed: _wide_values(dtype, shape, seed, case.profile == "special")
    try:
        yield
    finally:
        A.N, A.W, A._values = saved


# --------------------------------------------------------------------------- one case

def run_case(case: Case, ok_cells: set[str]) -> dict:
    """The case's outcome; `finding` is set when it is one."""
    op = OPERATIONS[case.op]
    cell = _attempt(case, op)
    if cell.outcome == "ok" and op.group == "map":
        cell.outcome, cell.error = _numpy_dtype(op, cell)
    finding = ""
    if cell.outcome == "wrong" and not cell.error:
        # Values differ: is it only the sign of a zero, or only at nan / inf results?
        if op.group in ELEMENTWISE and _attempt(case, op, _operand=_signed_like_view).outcome == "ok":
            cell.outcome = "signed zero"  # counted, not reported
        elif _attempt(case, op, _operand=_signed_like_view, _close=_finite_only).outcome == "ok":
            finding = NONFINITE
    if cell.outcome in ("wrong", "harness"):
        finding = finding or cell.outcome
        cell.error = cell.error or "values differ from NumPy's"
    elif cell.outcome in ("unsupported", "raises") and case.profile == "small" and cell.key() in ok_cells:
        # (Wide values may raise by design: an integer product past its dtype's range.)
        finding = "raises (its atlas cell is correct)"
    return {"case": asdict(case), "outcome": cell.outcome, "error": cell.error, "result_dtype": cell.result_dtype,
            "finding": finding}


def _attempt(case: Case, op: A.Op, **relaxations) -> A.Cell:
    """The case through the atlas's oracle; each relaxation wraps the atlas function it is
    passed as (`_operand=`, `_close=`) for this attempt."""
    cell = case.cell()
    threshold = pc._native._set_thread_placement(-1)
    _DTYPE_SEEN[0] = ""
    originals = {name: getattr(A, name) for name in relaxations}
    for name, relax in relaxations.items():
        setattr(A, name, relax(originals[name]))
    with atlas_set_to(case), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if case.storage == "file":
            pc._native._set_thread_placement(1024)
        try:
            A._run_cell(cell, op, case.seed * 7919 + case.index, A.VIEWS[case.view][0])
        except Exception as e:  # noqa: BLE001 - an oracle bug: reported, never silent
            cell.outcome, cell.error = "harness", f"{type(e).__name__}: {str(e)[:200]}"
        finally:
            if case.storage == "file":
                pc._native._set_thread_placement(threshold)
            for name, f in originals.items():
                setattr(A, name, f)
    return cell


def _signed_like_view(operand):
    """NumPy's operand with its zeros signed as PyCauset's view holds them (wraps `_operand`).

    A view's zeros take their sign from its arithmetic (a negated stored 0, `conj(x) * 2j`), and
    on a branch cut (sqrt, log, arcsin of a negative real) or under a division by zero that sign
    is the answer's. A case right only this way is counted as "signed zero", not filed.
    """
    def signed(*args):
        v, x, vdt = operand(*args)
        held = np.asarray(A._to_np(v))
        if held.shape != x.shape and held.size == x.size:
            held = held.reshape(x.shape)  # a row vector (v.T, v.H) exports as 1 x n
        if x.dtype.kind in "fc" and held.shape == x.shape:
            x = x.copy()
            for part in ("real", "imag") if x.dtype.kind == "c" else ("real",):
                ours, theirs = getattr(x, part), np.real(held) if part == "real" else np.imag(held)
                setattr(x, part, np.where((ours == 0) & (theirs == 0), np.copysign(0.0, theirs), ours))
        return v, x, vdt
    return signed


def _finite_only(close):
    """The values compared where neither result is nan or infinite (NONFINITE; wraps `_close`)."""
    def finite(got, ref, dtype, linalg):
        g, r = np.asarray(got), np.asarray(ref)
        if g.shape != r.shape and g.size == r.size:
            g = g.reshape(r.shape)
        if g.shape == r.shape and A.kind(dtype) in "fc":
            g, r = g.astype(np.complex128), r.astype(np.complex128)
            off = ~np.isfinite(g) | ~np.isfinite(r)
            g, r = np.where(off, 0, g), np.where(off, 0, r)
        return close(g, r, dtype, linalg)
    return finite


def _numpy_dtype(op: A.Op, cell: A.Cell) -> tuple[str, str]:
    """An element-wise function's result dtype is NumPy's for the operand's dtype."""
    src = _DTYPE_SEEN[0]
    if src not in DTYPES or cell.result_dtype not in A.DTYPES:
        return "ok", ""
    with np.errstate(all="ignore"):
        want = getattr(np, op.name[3:])(np.zeros(1, A.np_dtype(src))).dtype
    got = np.dtype(A.np_dtype(cell.result_dtype))
    if got == want or (want.kind in "iu" and got.kind in "iu" and got.itemsize >= want.itemsize):
        return "ok", ""  # (a wider integer: value bounds, ValueBounds.hpp, as for `*`)
    return "wrong", f"dtype {cell.result_dtype} for {src}, NumPy gives {want}"


def ok_cells() -> set[str]:
    with gzip.open(SNAPSHOT, "rt") as f:
        return {key for key, value in json.load(f).items() if value.startswith("ok")}


# --------------------------------------------------------------------------- worker and run

def worker(seed: int, start: int) -> None:
    """Run cases start, start + 1, ... until killed: a `start` line, then a `done` line each."""
    ok = ok_cells()
    for index in range(start, 1 << 62):
        # Each on a line of its own (after anything the engine printed without a newline).
        print(f"\nstart {index}", flush=True)
        print("\ndone " + json.dumps(run_case(draw(seed, index), ok)), flush=True)


def run(minutes: float, seed: int, case_timeout: float) -> tuple[list[dict], Counter, int]:
    """Cases for `minutes`, in a worker process restarted after a crash or a hang."""
    deadline = time.monotonic() + minutes * 60
    findings: list[dict] = []
    counts: Counter = Counter()
    index = cases = 0
    while time.monotonic() < deadline:
        proc = subprocess.Popen([sys.executable, "-m", "tests.fuzz.fuzz", "--worker", str(seed), str(index)],
                                stdout=subprocess.PIPE, text=True)
        queue: Queue = Queue()  # the worker's lines, read by a thread ("" at its end)
        threading.Thread(target=lambda: [*map(queue.put, proc.stdout), queue.put("")], daemon=True).start()
        current, started, lines = None, time.monotonic(), 0
        while True:
            left = min(deadline, started + case_timeout) - time.monotonic()
            try:
                line = queue.get(timeout=left) if left > 0 else None
            except Empty:
                line = None
            lines += bool(line and line.strip())
            if line and line.startswith("start "):
                current, started = int(line.split()[1]), time.monotonic()
            elif line and line.startswith("done "):
                result = json.loads(line[5:])
                cases += 1
                counts[(result["case"]["op"], result["outcome"])] += 1
                if result["finding"]:
                    findings.append(result)
                index, current = result["case"]["index"] + 1, None
            elif line:
                continue  # the engine's own output
            else:
                break
        hung = line is None  # (else the worker's output ended: it exited)
        if hung:
            proc.kill()
        proc.wait()
        if lines == 0 and time.monotonic() < deadline:
            raise RuntimeError(f"the fuzz worker died before its first case (exit code {proc.returncode})")
        if current is None:  # the deadline, or a worker that died between cases: go on from `index`
            continue
        if hung and time.monotonic() >= deadline and time.monotonic() - started < case_timeout:
            break  # the run's end cut the case short: not a hang
        case = draw(seed, current)
        what = f"hang (over {case_timeout:.0f} s)" if hung else f"crash (exit code {proc.returncode})"
        findings.append({"case": asdict(case), "outcome": what.split()[0], "error": what, "result_dtype": "",
                         "finding": what.split()[0]})
        counts[(case.op, what.split()[0])] += 1
        cases += 1
        index = current + 1
    return findings, counts, cases


def group(findings: list[dict], examples: int = 5) -> list[dict]:
    """Findings by signature: how many cases, and the smallest case of up to `examples` cells
    (of twice as many operations for NONFINITE)."""
    out: dict[str, dict] = {}
    for f in sorted(findings, key=lambda f: f["case"]["n"]):
        case = Case(**f["case"])
        g = out.setdefault(case.signature(f["finding"]), {"signature": case.signature(f["finding"]), "count": 0,
                                                          "cells": {}})
        g["count"] += 1
        nonfinite = f["finding"] == NONFINITE
        cell = case.op if nonfinite else f"{case.cell().key()}/{case.profile}"
        if cell not in g["cells"] and len(g["cells"]) < (2 * examples if nonfinite else examples):
            g["cells"][cell] = f
    return [dict(g, examples=list(g.pop("cells").values())) for _, g in sorted(out.items())]


def summary(findings: list[dict], counts: Counter, cases: int, seed: int, minutes: float) -> str:
    lines = [f"# Fuzz run: seed {seed}, {minutes:g} min, {cases} cases, {len(findings)} findings", ""]
    for g in findings:
        lines.append(f"- **{g['signature']}** ({g['count']} cases)")
        for f in g["examples"]:
            c = f["case"]
            lines.append(f"  - {Case(**c).cell().key()}/{c['profile']}, n = {c['n']}: {f['error']} "
                         f"(`python -m tests.fuzz.fuzz --repro {c['seed']}/{c['index']}`)")
    outcomes = sorted({o for _, o in counts})
    lines += ["", "| operation | " + " | ".join(outcomes) + " |", "|---" * (len(outcomes) + 1) + "|"]
    for name in OPERATIONS:
        row = [counts.get((name, o), 0) for o in outcomes]
        if any(row):
            lines.append(f"| {name} | " + " | ".join(str(v) for v in row) + " |")
    never = [name for name in OPERATIONS if not any(counts.get((name, o)) for o in outcomes)]
    if never:
        lines += ["", f"Not drawn this run: {', '.join(never)}"]
    return "\n".join(lines) + "\n"


def repro(spec: str) -> int:
    seed, index = (int(v) for v in spec.split("/"))
    case = draw(seed, index)
    print(json.dumps(asdict(case), indent=1))
    close = A._close

    def shown(got, ref, dtype, linalg):  # the oracle's comparisons, the worst element of a failing one
        ok = close(got, ref, dtype, linalg)
        g, r = np.asarray(got), np.asarray(ref)
        if not A.is_int(dtype) and (A.kind(dtype) == "c" or not np.iscomplexobj(r)):
            with np.errstate(all="ignore"):
                r = r.astype(A.np_dtype(dtype))
        if not ok and g.size == r.size and r.size:
            g, r = g.reshape(r.shape).astype(np.complex128), r.astype(np.complex128)
            with np.errstate(all="ignore"):
                diff = np.where((g == r) | (np.isnan(g) & np.isnan(r)), 0, np.abs(g - r))
            i = np.unravel_index(int(np.nanargmax(np.where(np.isnan(diff), np.inf, diff))), r.shape)
            print(f"compared as {dtype}: shape {r.shape}, worst at {i}: got {g[i]}, NumPy {r[i]}")
        elif not ok:
            print(f"compared as {dtype}: got shape {g.shape}, NumPy {r.shape}")
        return ok

    A._close = shown
    try:
        result = run_case(case, ok_cells())
    finally:
        A._close = close
    print(f"outcome: {result['outcome']}  result dtype: {result['result_dtype']}  finding: {result['finding'] or '-'}")
    if result["error"]:
        print(f"error: {result['error']}")
    return 1 if result["finding"] else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--seed", type=int, default=None, help="default: from the clock (printed)")
    p.add_argument("--out", default="fuzz-report")
    p.add_argument("--case-timeout", type=float, default=300)
    p.add_argument("--repro", metavar="SEED/INDEX")
    p.add_argument("--worker", nargs=2, type=int, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        worker(*args.worker)
        return 0
    if args.repro:
        return repro(args.repro)
    seed = args.seed if args.seed is not None else int(time.time()) % 1_000_000_007
    print(f"fuzz: seed {seed}, {args.minutes:g} min, {len(OPERATIONS)} operations", flush=True)
    findings, counts, cases = run(args.minutes, seed, args.case_timeout)
    findings = group(findings)
    text = summary(findings, counts, cases, seed, args.minutes)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "findings.json"), "w") as f:
        json.dump({"seed": seed, "cases": cases, "findings": findings}, f, indent=1)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)
    print(text.split("\n| operation")[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
