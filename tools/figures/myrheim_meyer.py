"""Myrheim-Meyer dimension estimates of sprinkled causal sets against their size, in 2, 3 and 4
dimensions: the mean and the spread (one standard deviation) over 20 seeds.

Saves documentation/docs/assets/figures/myrheim_meyer.png (Analyzing a Causal Set).
Run: PYTHONPATH=python MPLBACKEND=Agg python tools/figures/myrheim_meyer.py  (about 10 s)
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import pycauset as pc

import matplotlib.pyplot as plt
import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[2] / "documentation" / "docs" / "assets" / "figures"
COLORS = {2: "#257de0", 3: "#f47230", 4: "#00b894"}
INK, MUTED = "#191919", "#666666"
SIZES = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
SEEDS = range(20)


def main():
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor="white")
    for d, color in COLORS.items():
        st = pc.spacetime.MinkowskiDiamond(d)
        est = np.array([[pc.causet(n=n, spacetime=st, seed=s).myrheim_meyer_dimension() for s in SEEDS]
                        for n in SIZES])
        mean, sd = est.mean(axis=1), est.std(axis=1)
        ax.axhline(d, color="#d0d0d0", lw=1, zorder=0)
        ax.fill_between(SIZES, mean - sd, mean + sd, color=color, alpha=0.18, lw=0)
        ax.plot(SIZES, mean, color=color, lw=2, marker="o", ms=4)
        ax.text(SIZES[-1] * 1.12, mean[-1], f"{d}D diamond", color=INK, va="center", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(40, SIZES[-1] * 2.2)
    ax.set_xlabel("number of elements n", color=INK)
    ax.set_ylabel("Myrheim-Meyer estimate", color=INK)
    ax.set_title("Dimension from the order alone (mean and one standard deviation, 20 seeds)",
                 fontsize=10.5, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "myrheim_meyer.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
