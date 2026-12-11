"""PyCauset's speed over the best NumPy route for the causal-set workloads at n = 20,000.

The numbers are BENCHMARKS.md, "Causal-set workloads (R1)", the Windows table (i9-10850K,
10 cores, 2026-12-04; `python benchmarks/causal.py --n 2000 8000 20000`), column n = 20,000;
this script only draws them. Writes documentation/docs/assets/figures/causal_speedups.png."""
import os
import pathlib

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parents[2] / "documentation/docs/assets/figures/causal_speedups.png"

# (operation, NumPy time / PyCauset time), BENCHMARKS.md, n = 20,000 (a 4D Minkowski diamond).
ROWS = [
    ("links", 528),
    ("sprinkle", 341),
    ("longest chain", 214),
    ("future sizes (row sums)", 49),
    ("C @ C (interval sizes)", 37),
    ("relation count", 24),
    ("C @ C @ C (3-chains)", 12),
]

fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=150)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
names = [r[0] for r in ROWS][::-1]
vals = [r[1] for r in ROWS][::-1]
ax.barh(names, vals, height=0.6, color="#257de0", edgecolor="white", linewidth=2)
ax.set_xscale("log")
ax.set_xlim(1, 1500)
for y, v in enumerate(vals):
    ax.text(v * 1.08, y, f"{v}x", va="center", fontsize=8, color="#191919")
ax.axvline(1, color="#666666", lw=0.8)
ax.set_xlabel("NumPy time / PyCauset time (log scale; 1 = the same speed)", fontsize=9, color="#191919")
ax.tick_params(colors="#666666", labelsize=8)
ax.tick_params(axis="y", colors="#191919")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("Causal-set workloads, n = 20,000, against the best NumPy route", fontsize=10,
             color="#191919", loc="left")
fig.text(0.01, 0.01, "BENCHMARKS.md: Windows, i9-10850K (10 cores), 2026-12-04", fontsize=7, color="#666666")
fig.tight_layout(rect=(0, 0.04, 1, 1))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(OUT)
