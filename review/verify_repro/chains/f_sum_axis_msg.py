import numpy as np, pycauset as pc
M = pc.matrix(np.full((3, 3), 2**62, dtype=np.int64))
print(M.sum())                 # 41505174165846491136 (exact int)
try:
    M.sum(axis=0)              # documented OverflowError; the message names a matrix product
except OverflowError as e:
    print("OverflowError:", e)
