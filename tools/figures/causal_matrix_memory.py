"""The home page's figure: the memory an n-element causal matrix needs, as NumPy float64,
as NumPy bool, and as PyCauset's bit-packed strictly upper triangle.

The PyCauset line is n(n-1)/16 bytes; the dots are measured: the size of a `.pycauset` file
of a sprinkled causal set's matrix (header included) at a few n. The n = 10^6 point is the
out-of-core run in BENCHMARKS.md ("Bigger than RAM"). Run with MPLBACKEND=Agg:

    PYTHONPATH=python python tools/figures/causal_matrix_memory.py
"""
import os
import pathlib
import tempfile

import pycauset as pc  # before NumPy

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "documentation" / "docs" / "assets" / "figures" / "causal_matrix_memory.png"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"

measured_n = [1000, 4000, 16000]
measured_bytes = []
with tempfile.TemporaryDirectory() as d:
    for n in measured_n:
        c = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
        path = os.path.join(d, f"c{n}.pycauset")
        pc.save(c.C, path)
        measured_bytes.append(os.path.getsize(path))
        del c

n = np.logspace(3, 6.5, 200)
fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=150)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.loglog(n, 8 * n**2, color=ORANGE, lw=2, label="NumPy float64 (8 bytes a pair)")
ax.loglog(n, n**2, color=AQUA, lw=2, label="NumPy bool (1 byte a pair)")
ax.loglog(n, n * (n - 1) / 16, color=BLUE, lw=2, label="PyCauset causal matrix (1 bit a pair, one triangle)")
ax.plot(measured_n, measured_bytes, "o", color=BLUE, ms=7, mec="white", mew=1.5,
        label="PyCauset, measured file size")
ram = 32e9
ax.axhline(ram, color=MUTED, lw=1, ls="--")
ax.text(1.1e3, ram * 0.45, "32 GB: the RAM of the benchmark PC", color=MUTED, fontsize=8.5)
ax.plot([1e6], [62.5e9], "D", color=BLUE, ms=8, mec="white", mew=1.5)
ax.annotate("n = 1,000,000: 62.5 GB of bits,\nsprinkled and analysed from a file\n(BENCHMARKS.md)",
            xy=(1e6, 62.5e9), xytext=(1.3e5, 3e5), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
ax.plot([1e6], [8e12], "D", color=ORANGE, ms=7, mec="white", mew=1.5)
ax.text(8.0e5, 1.6e13, "NumPy float64: 8 TB", fontsize=8.5, color=INK, ha="right")
ax.set_xlabel("elements in the causal set, n", color=INK)
ax.set_ylabel("bytes for the n x n causal matrix", color=INK)
ax.set_title("Memory of a causal matrix by storage", color=INK, fontsize=11)
ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(MUTED)
ax.tick_params(colors=MUTED, labelsize=8.5)
ax.set_xlim(1e3, 3.2e6)
ax.set_ylim(3e4, 1e14)
ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=INK)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150, facecolor="white")
print(OUT, list(zip(measured_n, measured_bytes)))
