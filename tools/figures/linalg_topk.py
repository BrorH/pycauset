"""The Linear Algebra guide's eigenvalue figure: the whole spectrum against the top k.

Left: every eigenvalue of the Pauli-Jordan matrix iD of a 2-D sprinkle (n = 2000), with the
10 that `pc.eigvalsh(iD, k=10)` returns marked. Right: the time of the whole spectrum
(`pc.eigvalsh(iD)`, dense LAPACK) against the top 10 (`k=10`, Krylov on the causal bits) as n
grows, on the machine that runs the script. Public API only; about 20 s, under 1 GB.

    MPLBACKEND=Agg PYTHONPATH=python python tools/figures/linalg_topk.py
"""
from __future__ import annotations

import pathlib
import time

import matplotlib

matplotlib.use("Agg")
import pycauset as pc  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "documentation" / "docs" / "assets" / "figures" / "linalg_topk.png"
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b8b8b8", "#1f1f1f", "#6b6b6b"


def best(n, f, repeat):
    """The best of `repeat` timings of f(iD), each on a fresh iD: a matrix keeps its
    eigenvalues once computed (the derived-value cache), so a second call on one object is a
    lookup, not a solve."""
    t = []
    for _ in range(repeat):
        d = pc.pauli_jordan(pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1))
        t0 = time.perf_counter()
        f(d)
        t.append(time.perf_counter() - t0)
    return min(t)


def main() -> None:
    pc.set_progress(False)
    iD = pc.pauli_jordan(pc.spacetime.MinkowskiDiamond(2).sprinkle(2000, seed=1))
    w_all = np.sort(np.asarray(pc.eigvalsh(iD)))
    w_top = np.asarray(pc.eigvalsh(iD, k=10))

    ns = [500, 1000, 1500, 2000, 2500, 3000]
    t_all, t_top = [], []
    for n in ns:
        t_all.append(best(n, pc.eigvalsh, 1 if n > 2000 else 2))
        t_top.append(best(n, lambda d: pc.eigvalsh(d, k=10), 3))
        print(n, t_all[-1], t_top[-1])

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150, facecolor="white")

    idx = np.arange(len(w_all))
    a.scatter(idx, w_all, s=4, color=GREY, linewidths=0, label="every eigenvalue, eigvalsh(iD)")
    top_idx = [int(np.argmin(np.abs(w_all - w))) for w in w_top]
    a.scatter(top_idx, w_all[top_idx], s=36, color=BLUE, edgecolors="white", linewidths=1.2,
              zorder=3, label="eigvalsh(iD, k=10)")
    a.set_xlabel("index (ascending)")
    a.set_ylabel("eigenvalue")
    a.set_title("Spectrum of iD, 2-D sprinkle, n = 2000", color=INK, fontsize=10, loc="left")
    a.legend(frameon=False, loc="upper left")
    a.grid(alpha=0.25)

    b.plot(ns, t_all, color=ORANGE, lw=2, marker="o", ms=5)
    b.plot(ns, t_top, color=BLUE, lw=2, marker="o", ms=5)
    b.set_yscale("log")
    b.text(ns[-1], t_all[-1] * 1.35, "whole spectrum", color=INK, ha="right", va="bottom")
    b.text(ns[-1], t_top[-1] * 1.35, "top 10 (k=10)", color=INK, ha="right", va="bottom")
    b.set_xlabel("n (elements)")
    b.set_ylabel("seconds (log scale)")
    b.set_title("Time to the answer", color=INK, fontsize=10, loc="left")
    b.grid(alpha=0.25, which="both")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.99, 0.01, "measured by tools/figures/linalg_topk.py; one machine, times vary",
             ha="right", va="bottom", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
