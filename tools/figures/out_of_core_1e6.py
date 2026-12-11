"""The Storage and Memory guide's figure: what a causal set of 10^6 elements costs, run from a
62.5 GB file on a 32 GB machine.

No computation: the numbers are BENCHMARKS.md's "Bigger than RAM (R1)" rows, the explicit-read
run of 2026-12-06 (i9-10850K, 10 cores, 32 GB RAM, Samsung 970 EVO NVMe) and, for the
eigenvalues, the block eigensolver run of 2026-12-07 on the same machine. Run with MPLBACKEND=Agg:

    PYTHONPATH=python python tools/figures/out_of_core_1e6.py
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "documentation" / "docs" / "assets" / "figures" / "out_of_core_1e6.png"

BLUE, GREY = "#257de0", "#9aa5b1"
INK, MUTED = "#191919", "#666666"

# (label, seconds, peak private memory in GB or None, kind)
ROWS = [
    ("sprinkle (writes the 62.5 GB file)", 242, 0.88, "write"),
    ("relation count -> Myrheim-Meyer d", 22.3, 0.93, "pass"),
    ("future sizes (row sums)", 18.2, 1.25, "pass"),
    ("longest chain", 22.9, 0.85, "pass"),
    ("layers", 22.9, 0.85, "pass"),
    ("top 10 Pauli-Jordan eigenvalues", 344, None, "eig"),
]

fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
labels = [r[0] for r in ROWS][::-1]
secs = [r[1] for r in ROWS][::-1]
colors = [GREY if r[3] == "write" else BLUE for r in ROWS][::-1]
bars = ax.barh(labels, secs, color=colors, height=0.6)
for bar, (lab, s, mem, kind) in zip(bars, ROWS[::-1]):
    note = f"{s:g} s"
    if mem is not None:
        note += f"   ({mem:g} GB of RAM used)"
    elif kind == "eig":
        note += "   (15 passes over the file)"
    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2, note,
            va="center", fontsize=8, color=INK)
ax.set_xlim(0, 560)
ax.set_xlabel("seconds", color=MUTED, fontsize=9)
ax.tick_params(colors=INK, labelsize=8.5)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#cccccc")
ax.xaxis.grid(True, color="#eeeeee")
ax.set_axisbelow(True)
ax.set_title("A 4D causal set of 1,000,000 elements on a 32 GB PC: the causal matrix\n"
             "is a 62.5 GB file, and each operation reads it from disk",
             fontsize=9.5, color=INK, loc="left")
fig.text(0.01, 0.01, "Source: BENCHMARKS.md, \"Bigger than RAM\" (Windows, i9-10850K, NVMe; 2026-12-06/07)",
         fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(OUT)
