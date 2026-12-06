import pycauset as pc, numpy as np
H = pc.HermitianMatrix(1, dtype="complex_float64"); H[0, 0] = np.inf
for f in (2, 0):
    V = f * H
    print("f=%d: export" % f, np.asarray(V)[0, 0], " V[0,0]", V[0, 0], " V==0", np.asarray(V == 0)[0, 0], " copy", np.asarray(V.copy())[0, 0],
          " sum", V.sum(), " V+0", np.asarray(V + 0)[0, 0], " 2+V", np.asarray(2 + V)[0, 0], " V+V", np.asarray(V + V)[0, 0])
K = pc.SkewHermitianMatrix(1, dtype="complex_float64"); K[0, 0] = complex(0, -np.inf)
W = 1.5 * K
print("skew: export", np.asarray(W)[0, 0], " 127 + W", np.asarray(127 + W)[0, 0], " numpy on export", np.asarray(W)[0, 0] + 127)
print("numpy:", 2 * np.array([np.inf]), 0 * np.array([np.inf]))
