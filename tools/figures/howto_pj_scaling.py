"""The how-to figure for the Pauli-Jordan spectrum of a large causal set.

Left: the time to sprinkle a 2-D causal set and to get the 10 eigenvalues of largest magnitude of
its Pauli-Jordan matrix (`pc.eigvalsh(pc.pauli_jordan(c), k=10)`, Krylov on the causal bits), as
n grows, on the machine that runs the script; the n = 10^6 point is BENCHMARKS.md's out-of-core
run (4-D diamond, the bits a 62.5 GB file, 344 s). Right: the memory the same matrix needs as
bits (what PyCauset holds) and as a dense complex128 array (what a dense eigensolver needs), with
a 32 GB machine's RAM for scale. Public API only; about 20 s, under 1 GB.

    MPLBACKEND=Agg PYTHONPATH=python python tools/figures/howto_pj_scaling.py
"""
from __future__ import annotations

import pathlib
import time

import matplotlib

matplotlib.use("Agg")
import pycauset as pc  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = (pathlib.Path(__file__).resolve().parents[2] / "documentation" / "docs" / "assets" / "figures"
       / "howto_pj_scaling.png")
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#1f1f1f", "#6b6b6b"
SIZES = [2_000, 5_000, 10_000, 20_000, 40_000, 70_000]


def measure(n: int) -> tuple[float, float]:
    """Seconds to sprinkle n elements and to get the top 10 eigenvalues of iD (best of 2)."""
    ts, te = [], []
    for _ in range(2):
        t0 = time.perf_counter()
        c = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1)
        t1 = time.perf_counter()
        pc.eigvalsh(pc.pauli_jordan(c), k=10)  # a fresh iD each time: no cached result
        t2 = time.perf_counter()
        ts.append(t1 - t0)
        te.append(t2 - t1)
        del c
    return min(ts), min(te)


def main() -> None:
    sprinkle, eig = [], []
    for n in SIZES:
        s, e = measure(n)
        sprinkle.append(s)
        eig.append(e)
        print(f"n = {n:>6}: sprinkle {s:.3f} s, top 10 {e:.3f} s")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor="white")

    ax1.loglog(SIZES, eig, "o-", color=BLUE, lw=2, label="top 10 eigenvalues, eigvalsh(iD, k=10)")
    ax1.loglog(SIZES, sprinkle, "o-", color=ORANGE, lw=2, label="sprinkle, MinkowskiDiamond(2).sprinkle(n)")
    ax1.loglog([1e6], [344], "D", color=BLUE, ms=8, mfc="white", mew=2)
    ax1.annotate("n = 10^6 (4-D), out of core:\n62.5 GB file, 344 s\n(BENCHMARKS.md)", (1e6, 344),
                 xytext=(1.6e5, 0.6), fontsize=9, color=INK, arrowprops={"arrowstyle": "-", "color": INK2})
    ax1.set_xlabel("n (elements)")
    ax1.set_ylabel("seconds (log scale)")
    ax1.set_title("Time to the answer", loc="left")
    ax1.set_xlim(1.2e3, 3e6)
    ax1.grid(True, which="major", color="#e6e6e6")
    ax1.legend(frameon=False, fontsize=9, loc="upper left")
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    n = np.logspace(3, 6, 50)
    ax2.loglog(n, n * n / 16, color=BLUE, lw=2, label="causal bits (PyCauset)")
    ax2.loglog(n, 16 * n * n, color=ORANGE, lw=2, label="dense complex128 iD")
    ax2.axhline(32e9, color=GREY, ls="--", lw=1)
    ax2.text(1.1e3, 45e9, "32 GB of RAM", color=INK2, fontsize=9)
    ax2.set_xlabel("n (elements)")
    ax2.set_ylabel("bytes (log scale)")
    ax2.set_title("Memory of the Pauli-Jordan matrix", loc="left")
    ax2.grid(True, which="major", color="#e6e6e6")
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    fig.text(0.99, 0.01, "measured by tools/figures/howto_pj_scaling.py; one machine, times vary",
             ha="right", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
