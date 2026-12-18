"""The anatomy of a sprinkled causal set: links, the past and future of an element, an
interval and a longest chain, drawn at the elements' coordinates.

Saves documentation/docs/assets/figures/causet_anatomy.png (the Causal Sets guide).
Run: PYTHONPATH=python MPLBACKEND=Agg python tools/figures/causet_anatomy.py
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import pycauset as pc

import matplotlib.pyplot as plt
import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[2] / "documentation" / "docs" / "assets" / "figures"
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#b8b8b8", "#191919"


def diamond(ax):
    ax.plot([0, 0.5, 0, -0.5, 0], [0, 0.5, 1, 0.5, 0], color=GREY, lw=1)
    ax.set_aspect("equal")
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(120, seed=4)
    xy = c.coordinates()  # columns (t, x)
    t, x = xy[:, 0], xy[:, 1]
    L = np.asarray(c.links())

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), facecolor="white")

    # 1: the links (the Hasse diagram)
    ax = axes[0]
    diamond(ax)
    for i, j in np.argwhere(L):
        ax.plot([x[i], x[j]], [t[i], t[j]], color=GREY, lw=0.6, zorder=1)
    ax.scatter(x, t, s=12, color=INK, zorder=2)
    ax.set_title("links(): the Hasse diagram", fontsize=11, color=INK)

    # 2: past and future of one element
    ax = axes[1]
    diamond(ax)
    e = int(np.argmin(np.abs(t - 0.5) + np.abs(x)))
    past, fut = c.past(e), c.future(e)
    ax.scatter(x, t, s=12, color=GREY, zorder=1)
    ax.scatter(x[past], t[past], s=16, color=BLUE, zorder=2, label=f"past({e}): {len(past)}")
    ax.scatter(x[fut], t[fut], s=16, color=ORANGE, zorder=2, label=f"future({e}): {len(fut)}")
    ax.scatter([x[e]], [t[e]], s=60, color=INK, zorder=3, marker="*")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    ax.set_title("past(x) and future(x)", fontsize=11, color=INK)

    # 3: an interval and a longest chain
    ax = axes[2]
    diamond(ax)
    chain = c.longest_chain()
    lo, hi = int(chain[1]), int(chain[-2])
    inter = c.interval(lo, hi)
    ax.scatter(x, t, s=12, color=GREY, zorder=1)
    ax.scatter(x[inter], t[inter], s=16, color=AQUA, zorder=2, label=f"interval: {len(inter)} elements")
    ax.plot(x[chain], t[chain], color=INK, lw=1.5, zorder=3, label=f"longest chain: {len(chain)}")
    ax.scatter(x[chain], t[chain], s=18, color=INK, zorder=3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    ax.set_title("interval(x, y) and longest_chain()", fontsize=11, color=INK)

    fig.text(0.5, 0.01, "MinkowskiDiamond(2).sprinkle(120, seed=4): 120 elements sprinkled into the 2D "
             "Minkowski diamond "
             "(time up, space across)", ha="center", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "causet_anatomy.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
