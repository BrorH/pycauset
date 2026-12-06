import os, numpy as np, pycauset as pc
pc.set_num_threads(2)
p = "trunc_after_load.pycauset"
pc.save(pc.matrix(np.ones((1000, 1000))), p)
M = pc.load(p)
os.remove(p)                        # deleting is harmless (mapping survives)
print("after delete:", M.sum())
pc.save(pc.matrix(np.ones((1000, 1000))), p)
M = pc.load(p)
with open(p, "r+b") as f: f.truncate(4096)   # another program shrinks the file in place
print("after truncate:", M.sum())
