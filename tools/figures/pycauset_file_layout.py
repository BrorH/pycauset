"""The PyCauset File Format guide's figure: the parts of a real `.pycauset` file, drawn from
the offsets in its header.

A 256 x 256 float64 matrix is saved after its determinant and inverse were computed, so the
file carries a derived-value section (the inverse) between the payload and the metadata. The
offsets are read from the file's header with `struct` (the layout of
documentation/internals/PyCauset Container Format.md). Run with MPLBACKEND=Agg:

    PYTHONPATH=python python tools/figures/pycauset_file_layout.py
"""
import os
import pathlib
import struct
import tempfile

import pycauset as pc  # before NumPy

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "documentation" / "docs" / "assets" / "figures" / "pycauset_file_layout.png"

INK, MUTED = "#191919", "#666666"
COLORS = {"header": "#9aa5b1", "payload": "#257de0", "derived": "#00b894", "metadata": "#f47230"}

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "A.pycauset")
    A = pc.matrix(np.random.default_rng(0).standard_normal((256, 256)))
    pc.det(A)
    pc.inv(A)
    pc.save(A, path)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(4096)
    del A

slots = []
for base in (16, 16 + 128):  # slot A, slot B: seven u64 fields
    gen, p_off, p_len, m_off, m_len, _, _ = struct.unpack_from("<7Q", head, base)
    slots.append((gen, p_off, p_len, m_off, m_len))
gen, p_off, p_len, m_off, m_len = max(slots)

parts = [
    ("header", 0, p_off, 2.1, f"header\n{p_off:,} B\nmagic, version,\ntwo CRC-checked slots"),
    ("payload", p_off, p_len, 3.6, f"payload\n{p_len:,} B\nthe values, memory-mapped\nwhen the file is loaded"),
    ("derived", p_off + p_len, m_off - (p_off + p_len), 3.0,
     f"derived values\n{m_off - (p_off + p_len):,} B\nthe saved inverse"),
    ("metadata", m_off, m_len, 2.2, f"metadata\n{m_len:,} B\nshape, dtype, class,\nview, checksum, ..."),
]

fig, ax = plt.subplots(figsize=(7.2, 2.4), dpi=150)
fig.patch.set_facecolor("white")
x = 0.0
for kind, start, length, width, label in parts:
    ax.add_patch(Rectangle((x, 0), width, 1, facecolor=COLORS[kind], edgecolor="white", linewidth=3))
    light = kind in ("header",)
    ax.text(x + width / 2, 0.5, label, fontsize=7.5, ha="center", va="center",
            color=INK if light else "white", linespacing=1.3)
    ax.text(x, -0.12, f"{start:,}", fontsize=6.5, color=MUTED, ha="left", va="top")
    x += width
ax.text(x, -0.12, f"{size:,}", fontsize=6.5, color=MUTED, ha="right", va="top")
ax.set_xlim(-0.05, x + 0.05)
ax.set_ylim(-0.35, 1.05)
ax.axis("off")
ax.set_title(f"A saved 256 x 256 float64 matrix with its inverse: {size:,} bytes"
             "\n(widths not to scale; start offsets in bytes below)", fontsize=8.5, color=INK, loc="left")
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(OUT, size, p_off, p_len, m_off, m_len)
