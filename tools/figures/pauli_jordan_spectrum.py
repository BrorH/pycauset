"""The positive eigenvalues of the Pauli-Jordan matrix iD of 2D sprinkles of three sizes,
divided by n, against their rank k: the spectra fall on one curve.

Saves documentation/docs/assets/figures/pauli_jordan_spectrum.png (the Pauli-Jordan guide).
Run: PYTHONPATH=python MPLBACKEND=Agg python tools/figures/pauli_jordan_spectrum.py  (about 5 s)
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import pycauset as pc

import matplotlib.pyplot as plt
import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[2] / "documentation" / "docs" / "assets" / "figures"
COLORS = {500: "#257de0", 1000: "#f47230", 2000: "#00b894"}
INK, MUTED = "#191919", "#666666"


def main():
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor="white")
    for n, color in COLORS.items():
        c = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1)
        w = np.asarray(pc.eigvalsh(pc.pauli_jordan(c)))
        pos = np.sort(w[w > 1e-9 * w.max()])[::-1]  # the rounding-level zeros left out
        k = np.arange(1, len(pos) + 1)
        ax.loglog(k, pos / n, ".", ms=3.5, color=color, label=f"n = {n}")
    k = np.arange(1, 1001)
    ax.loglog(k, 1 / (2 * np.pi * k), "--", color=MUTED, lw=1, label="1 / (2 pi k)")
    ax.set_xlabel("rank k of the positive eigenvalue", color=INK)
    ax.set_ylabel("eigenvalue / n", color=INK)
    ax.set_title("Positive spectrum of iD, 2D diamond (pc.eigvalsh(pc.pauli_jordan(c)))",
                 fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "pauli_jordan_spectrum.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
