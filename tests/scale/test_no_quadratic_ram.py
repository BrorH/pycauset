"""No operation needs memory quadratic in n once its operands are past RAM (Out of Core.md).

Every common operation runs here with nothing fitting in RAM (the `_NoRam` margin of
tests/engine/test_out_of_core.py: every new object is a file), on file-backed operands of
n = 3000 (a dense float64 operand is 72 MB): dense float64 and int32 matrices, a causal matrix,
a 2 x 2 block grid, vectors. A sampler process records, while each call runs, the peak growth
of the process's anonymous memory (RssAnon: what cannot be paged out to the operands' files);
the engine counts the bytes of every backing file it makes (`_files_created_bytes`,
temporaries included). Each call must end one of two ways:

- `stream`: it completes, its anonymous memory grows by O(n) (below a quarter of one dense
  float64 operand, which is O(n^2)) and it maps at most its result's bytes in new files (plus
  O(n));
- `refuse`: it raises MemoryError before it writes anything: no O(n^2) file, no O(n^2)
  anonymous memory, no work (blocks-ooc.md item 1: at n = 10^5 the old refusals wrote 80-160 GB
  first).

Linux only (/proc); about 20 s. A case marked `xfail(strict=True)` is a known gap with the
work item that closes it: when it passes, the marker goes.
"""
from __future__ import annotations

import gc
import os
import select
import subprocess
import sys
import warnings

import pycauset as pc  # before NumPy

import numpy as np
import pytest

N = 3000
MIB = 1 << 20
DENSE = N * N * 8                # one dense float64 operand
ANON_BUDGET = DENSE // 4         # O(n) extra anonymous memory: well below one n x n copy
SLACK = 4 * MIB                  # O(n) files: vectors, a row panel's scratch

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc (Linux)")


# ------------------------------------------------------------------------------- the sampler
def _anon(pid: int | str) -> int:
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) * 1024
    return 0


def _watch(pid: str) -> None:
    """In the sampler process: every 2 ms the peak; a line on stdin answers it and resets."""
    peak = 0
    while True:
        ready, _, _ = select.select([sys.stdin], [], [], 0.002)
        if ready:
            if not sys.stdin.readline():
                return
            print(peak, flush=True)
            peak = _anon(pid)
            continue
        peak = max(peak, _anon(pid))


class _Sampler:
    def __init__(self):
        self.p = subprocess.Popen([sys.executable, __file__, "watch", str(os.getpid())],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def peak(self) -> int:
        self.p.stdin.write("\n")
        self.p.stdin.flush()
        return int(self.p.stdout.readline())

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait(10)


# ------------------------------------------------------------------------------- the operands
@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("noram"))
    native = pc._native
    saved = (native._get_ram_safety_margin(), pc.get_memory_threshold())
    pc.set_backing_dir(d)
    native._set_ram_safety_margin(1 << 62)
    pc.set_memory_threshold(0)
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(7)
    a = rng.standard_normal((N, N))
    ops = {}
    ops["A"] = pc.matrix(a)
    ops["S"] = pc.matrix(a + a.T)
    ops["I32"] = pc.matrix(rng.integers(-5, 5, (N, N)).astype(np.int32))
    del a
    cs = pc.causet(n=N, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=3)
    ops["cs"], ops["C"] = cs, cs.C
    h = N // 2
    A = ops["A"]
    ops["G"] = pc.BlockMatrix([[A[:h, :h], A[:h, h:]], [A[h:, :h], A[h:, h:]]])
    ops["v"] = pc.vector(rng.standard_normal(N))
    gc.collect()
    sampler = _Sampler()
    yield ops, sampler
    sampler.close()
    native._set_ram_safety_margin(saved[0])
    pc.set_memory_threshold(saved[1])


def _gap(item: str):
    return pytest.mark.xfail(strict=True, reason=f"known gap: {item}")


# name -> (call, expected outcome, result bytes it may map in new files)
STREAM, REFUSE = "stream", "refuse"
D, F32, VEC = DENSE, DENSE // 2, 8 * N
KRYLOV = 1024 * VEC  # a top-k solver's basis and work vectors: n x m, O(n) for a fixed k
CASES = {
    # element-wise, comparisons, conversions
    "A + A": (lambda o: o["A"] + o["A"], STREAM, D),
    "A * 2": (lambda o: o["A"] * 2.0, STREAM, D),
    "exp(A)": (lambda o: pc.exp(o["A"]), STREAM, D),
    "A > 0": (lambda o: o["A"] > 0, STREAM, D // 8),
    "A.astype(float32)": (lambda o: o["A"].astype(pc.float32), STREAM, F32),
    "A.copy()": (lambda o: o["A"].copy(), STREAM, D),
    "I32 + I32": (lambda o: o["I32"] + o["I32"], STREAM, F32),
    # reductions
    "sum(A)": (lambda o: pc.sum(o["A"]), STREAM, 0),
    "sum(A, axis=1)": (lambda o: pc.sum(o["A"], axis=1), STREAM, VEC),
    "max(A)": (lambda o: pc.max(o["A"]), STREAM, 0),
    "norm(A)": (lambda o: pc.norm(o["A"]), STREAM, 0),
    "sum(C, axis=1)": (lambda o: pc.sum(o["C"], axis=1), STREAM, VEC),
    # products
    "A @ v": (lambda o: o["A"] @ o["v"], STREAM, VEC),
    "A @ A": (lambda o: o["A"] @ o["A"], STREAM, D),
    "A.T @ A": pytest.param(lambda o: o["A"].T @ o["A"], STREAM, D // 2 + VEC,
                            marks=_gap("the dense product is written, then packed as symmetric")),
    "I32 @ v": pytest.param(lambda o: o["I32"] @ o["v"], STREAM, VEC,
                            marks=_gap("an integer matvec writes the matrix out as float64 (week plan P1)")),
    "C @ v": (lambda o: o["C"] @ o["v"], STREAM, VEC),
    "C @ C": (lambda o: o["C"] @ o["C"], STREAM, N * N),
    # top-k eigen (the full solvers refuse below)
    "eigvalsh(S, k=4)": (lambda o: pc.eigvalsh(o["S"], k=4), STREAM,KRYLOV),
    "eigvals_arnoldi(A, 4)": (lambda o: pc.eigvals_arnoldi(o["A"], 4), STREAM,KRYLOV),
    "eigvalsh(iD, k=4)": (lambda o: pc.eigvalsh(o["cs"].pauli_jordan(), k=4), STREAM,KRYLOV),
    # block grids
    "G + G": (lambda o: o["G"] + o["G"], STREAM, D),
    "sum(G)": (lambda o: pc.sum(o["G"]), STREAM, 0),
    "sum(G, axis=1)": (lambda o: pc.sum(o["G"], axis=1), STREAM, VEC),
    "G @ v": pytest.param(lambda o: o["G"] @ o["v"], STREAM, VEC,
                          marks=_gap("grid @ v makes a temporary per leaf (blocks-ooc.md item 4)")),
    "G @ G": pytest.param(lambda o: o["G"] @ o["G"], STREAM, D,
                          marks=_gap("block::matmul allocates a tile per inner block (blocks-ooc.md item 3)")),
    # dense LAPACK past RAM: refused, before any work
    "det(A)": (lambda o: pc.det(o["A"]), REFUSE, 0),
    "slogdet(A)": (lambda o: pc.slogdet(o["A"]), REFUSE, 0),
    "solve(A, v)": (lambda o: pc.solve(o["A"], o["v"]), REFUSE, 0),
    "eigh(S)": pytest.param(lambda o: pc.eigh(o["S"]), REFUSE, 0,
                            marks=_gap("the eigenvector matrix is made first (blocks-ooc.md item 1)")),
    "eigvalsh(S)": (lambda o: pc.eigvalsh(o["S"]), REFUSE, 0),
    "eig(A)": pytest.param(lambda o: pc.eig(o["A"]), REFUSE, 0,
                          marks=_gap("the outputs are made before the RAM check (blocks-ooc.md item 1)")),
    "svd(A)": pytest.param(lambda o: pc.svd(o["A"]), REFUSE, 0,
                          marks=_gap("the outputs are made before the RAM check (blocks-ooc.md item 1)")),
    "qr(A)": pytest.param(lambda o: pc.qr(o["A"]), REFUSE, 0,
                         marks=_gap("the outputs are made before the RAM check (blocks-ooc.md item 1)")),
    "lu(A)": pytest.param(lambda o: pc.lu(o["A"]), REFUSE, 0,
                         marks=_gap("the outputs are made before the RAM check (blocks-ooc.md item 1)")),
    "cholesky(S)": pytest.param(lambda o: pc.cholesky(o["S"]), REFUSE, 0,
                               marks=_gap("the outputs are made before the RAM check (blocks-ooc.md item 1)")),
    "det(I32)": pytest.param(lambda o: pc.det(o["I32"]), REFUSE, 0,
                             marks=_gap("converted to float64 before the RAM check (blocks-ooc.md item 1)")),
    "solve(I32, v)": pytest.param(lambda o: pc.solve(o["I32"], o["v"]), REFUSE, 0,
                                  marks=_gap("converted to float64 before the RAM check (blocks-ooc.md item 1)")),
    "inv(A)": pytest.param(lambda o: pc.inv(o["A"]), REFUSE, 0,
                           marks=_gap("the identity right-hand side is made first (blocks-ooc.md item 1)")),
    "det(G)": pytest.param(lambda o: pc.det(o["G"]), REFUSE, 0,
                           marks=_gap("the grid is assembled first (blocks-ooc.md item 1)")),
    "inv(G)": pytest.param(lambda o: pc.inv(o["G"]), REFUSE, 0,
                           marks=_gap("the grid is assembled first (blocks-ooc.md item 1)")),
}


def _params():
    for name, case in CASES.items():
        if hasattr(case, "marks"):  # (a pytest.param is a tuple too)
            yield pytest.param(*case.values, id=name, marks=case.marks)
        else:
            yield pytest.param(*case, id=name)


@pytest.mark.parametrize("call,outcome,result_bytes", list(_params()))
def test_no_quadratic_ram(env, call, outcome, result_bytes):
    ops, sampler = env
    gc.collect()
    sampler.peak()  # (resets it)
    anon0, files0 = _anon("self"), pc._native._files_created_bytes()
    raised = None
    try:
        r = call(ops)
        if isinstance(r, pc.MatrixBase):
            r = pc.materialize(r)  # a lazy result's work happens here
    except MemoryError as e:
        raised = e
    grew_files = pc._native._files_created_bytes() - files0
    grew_anon = sampler.peak() - anon0
    r = None  # noqa: F841 (the result is freed before the next case's baseline)
    facts = f"anonymous +{grew_anon / MIB:.1f} MB, new files {grew_files / MIB:.1f} MB"
    if outcome == REFUSE:
        assert raised is not None, f"expected MemoryError past RAM ({facts})"
        assert grew_files <= SLACK, f"refused after writing O(n^2) files: {facts}"
    else:
        assert raised is None, f"refused: {raised}"
        assert grew_files <= result_bytes + SLACK, f"more files than the result ({result_bytes / MIB:.1f} MB): {facts}"
    assert grew_anon <= ANON_BUDGET, f"O(n^2) anonymous memory: {facts}"


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "watch":
    _watch(sys.argv[2])
