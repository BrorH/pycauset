"""Where the time goes in `P = A @ A; B = 2 * P; pc.save(B, path)`, eager and lazy.

Times the three lines twice on this machine: once with the product computed on its line
(`pc.materialize(A @ A)`, what an eager library does) and once as PyCauset runs it by default
(the product is pending until the save reads it). Writes
documentation/docs/assets/figures/lazy_timeline.png. n = 3000: three float64 matrices of 72 MB
and one 72 MB file in a temporary directory; runs in a few seconds."""
import os
import pathlib
import tempfile
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import pycauset as pc  # before NumPy (Performance Guide)

import matplotlib.pyplot as plt
import numpy as np

N = 3000
OUT = pathlib.Path(__file__).resolve().parents[2] / "documentation/docs/assets/figures/lazy_timeline.png"


def run(eager: bool, A, path):
    """Seconds spent on each of the three lines."""
    t0 = time.perf_counter()
    P = pc.materialize(A @ A) if eager else A @ A
    t1 = time.perf_counter()
    B = 2 * P
    t2 = time.perf_counter()
    pc.save(B, path)
    t3 = time.perf_counter()
    os.remove(path)
    return t1 - t0, t2 - t1, t3 - t2


def best_of(k, eager, A, path):
    runs = [run(eager, A, path) for _ in range(k)]
    return min(runs, key=sum)


A = pc.asarray(np.random.default_rng(0).standard_normal((N, N)))
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "B.pycauset")
    run(True, A, path)  # warm up BLAS threads and the file system
    eager = best_of(3, True, A, path)
    lazy = best_of(3, False, A, path)
    # The save of the lazy run, split: the product it computes, then the write (the eager
    # run's save is the write alone).
write_s = eager[2]
lazy_product_s = max(lazy[2] - write_s, 0.0)

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=150)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

rows = [
    ("eager", [("P = A @ A", eager[0], BLUE), ("B = 2 * P", eager[1], GREY), ("save: write", eager[2], ORANGE)]),
    ("lazy (default)", [("P = A @ A", lazy[0], BLUE), ("B = 2 * P", lazy[1], GREY),
                        ("save: compute the product", lazy_product_s, BLUE), ("save: write", write_s, ORANGE)]),
]
for y, (name, segs) in enumerate(reversed(rows)):
    x = 0.0
    for label, w, color in segs:
        ax.barh(y, w, left=x, height=0.5, color=color, edgecolor="white", linewidth=2)
        if w > 0.04 * (sum(eager) * 1.1):
            ax.text(x + w / 2, y, label, ha="center", va="center", color="white", fontsize=8)
        x += w
ax.set_yticks([0, 1], [r[0] for r in reversed(rows)], fontsize=9, color="#191919")
total = max(sum(eager), sum(lazy))
ax.set_xlim(0, total * 1.05)
ax.set_xlabel("seconds since the first line", fontsize=9, color="#191919")

# Where each line of the program ends, on the lazy row.
marks = np.cumsum(lazy)
ax.annotate("lines 1 and 2 return at once; the save computes the product", xy=(marks[1], -0.27),
            xytext=(marks[1] + total * 0.03, -0.62), fontsize=8, color=GREY, va="center",
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
ax.set_ylim(-0.8, 1.4)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(colors="#666666", labelsize=8)
ax.set_title(f"P = A @ A; B = 2 * P; pc.save(B): float64, n = {N:,}", fontsize=10, color="#191919", loc="left")
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(f"eager {[f'{t:.3f}' for t in eager]}  lazy {[f'{t:.3f}' for t in lazy]}  -> {OUT}")
