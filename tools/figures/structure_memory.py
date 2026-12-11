"""Bytes per structure class at n = 2048: the size of each matrix saved with pc.save, next to
the NumPy arrays that would hold the same matrix. Writes
documentation/docs/assets/figures/structure_memory.png. Runs in a few seconds; the largest
file it writes is 34 MB (in a temporary directory, deleted at the end)."""
import os
import pathlib
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")

import pycauset as pc  # before NumPy (Performance Guide)

import matplotlib.pyplot as plt
import numpy as np

N = 2048
OUT = pathlib.Path(__file__).resolve().parents[2] / "documentation/docs/assets/figures/structure_memory.png"


def saved_bytes(make):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.pycauset")
        M = make()
        pc.save(M, path)
        M.close()
        return os.path.getsize(path)


rows = [
    ("DenseMatrix complex128", lambda: pc.zeros((N, N), dtype="complex128")),
    ("DenseMatrix float64", lambda: pc.zeros((N, N))),
    ("HermitianMatrix complex128", lambda: pc.HermitianMatrix(N, dtype="complex128")),
    ("SymmetricMatrix float64", lambda: pc.SymmetricMatrix(N, dtype="float64")),
    ("TriangularMatrix float64", lambda: pc.TriangularMatrix(N, dtype="float64")),
    ("DenseMatrix float32", lambda: pc.zeros((N, N), dtype="float32")),
    ("DenseMatrix int8", lambda: pc.zeros((N, N), dtype="int8")),
    ("DenseMatrix bool (bits)", lambda: pc.zeros((N, N), dtype="bool")),
    ("causal matrix (bool triangle)", lambda: pc.causal_matrix(N)),
    ("DiagonalMatrix float64", lambda: pc.DiagonalMatrix(N, dtype="float64")),
    ("IdentityMatrix", lambda: pc.identity(N)),
]
measured = [(name, saved_bytes(make), "pycauset") for name, make in rows]
numpy_rows = [
    ("NumPy float64 array", np.zeros((1, 1)).itemsize * N * N, "numpy"),
    ("NumPy bool array", np.zeros((1, 1), dtype=bool).itemsize * N * N, "numpy"),
]
data = sorted(measured + numpy_rows, key=lambda r: r[1])

fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150, facecolor="white")
colors = {"pycauset": "#257de0", "numpy": "#9c9c9c"}
y = np.arange(len(data))
ax.barh(y, [r[1] for r in data], color=[colors[r[2]] for r in data], height=0.7)
ax.set_xscale("log")
ax.set_yticks(y, [r[0] for r in data], fontsize=9)
ax.set_xlim(1e3, 3e8)
for yi, (_, b, _) in zip(y, data):
    label = f"{b / 1e6:.1f} MB" if b >= 1e5 else f"{b / 1e3:.1f} kB"
    ax.text(b * 1.15, yi, label, va="center", fontsize=8, color="#191919")
ax.set_xlabel("bytes (log scale)")
ax.set_title(f"One {N} x {N} matrix, by structure class\n"
             "blue: size of the saved .pycauset file (about 4 kB is the header); grey: NumPy's array",
             fontsize=10, loc="left")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150, facecolor="white")
for name, b, _ in data:
    print(f"{name:32s} {b:>12,d}")
