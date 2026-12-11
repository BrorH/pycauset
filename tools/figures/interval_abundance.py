"""Interval abundances: N_k, the number of related pairs with exactly k elements between them,
for sprinkles into the 2D and 4D Minkowski diamonds, counted in the engine from C @ C.

Saves documentation/docs/assets/figures/interval_abundance.png (Analyzing a Causal Set).
Run: PYTHONPATH=python MPLBACKEND=Agg python tools/figures/interval_abundance.py  (about 5 s)
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import pycauset as pc

import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parents[2] / "documentation" / "docs" / "assets" / "figures"
COLORS = {2: "#257de0", 4: "#f47230"}
INK, MUTED = "#191919", "#666666"
N, KMAX = 2000, 30


def main():
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor="white")
    for d, color in COLORS.items():
        c = pc.causet(n=N, spacetime=pc.spacetime.MinkowskiDiamond(d), seed=1)
        C = c.C
        P = C @ C  # P[i, j]: the number of elements between i and j
        counts = [int(pc.sum((P == k) & C)) for k in range(KMAX + 1)]
        ax.semilogy(range(KMAX + 1), counts, marker="o", ms=4, lw=1.5, color=color, label=f"{d}D diamond")
    ax.set_xlabel("k, elements strictly inside the interval", color=INK)
    ax.set_ylabel("N_k, number of intervals", color=INK)
    ax.set_title(f"Interval abundances of two sprinkles of n = {N}", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "interval_abundance.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
