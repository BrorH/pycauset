"""100,000 points whose causal matrix lives in a file, not in RAM (about a minute).

The causal matrix of 100,000 points is a 625 MB bit triangle. New objects live in RAM while they
fit; the demo caps PyCauset's memory at 256 MiB (set_memory_limit), so this one goes to a file.
"""

import pycauset as pc

pc.set_memory_limit(256 * 2**20)
c = pc.spacetime.MinkowskiDiamond(3).sprinkle(100_000, seed=42)
print("causal matrix stored in:", c.C.backing_file)  # a .pycauset-tmp file
print("relations:", pc.sum(c.C))

pc.plot_embedding(c).show()  # a seeded random 50,000-point subset, with a warning
