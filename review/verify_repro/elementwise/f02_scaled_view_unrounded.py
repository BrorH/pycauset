import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np
S = pc.matrix(np.array([[16777215.0]], np.float32)) * 3          # float32 view; 3 * 16777215 = 50331645 rounds to 50331644
print("float32: export", np.asarray(S)[0, 0], "S[0,0]", S[0, 0], "max", S.max(), "| sum", S.sum(), "mean", S.mean(), "norm", pc.norm(S))
h = pc.vector(np.array([138.4], np.float16)) * 3                  # float16 view: 415.125 rounds to 415
print("float16 vector: export", np.asarray(h)[0], "h[0]", h[0], "| h.sum()", h.sum(), "h.mean()", h.mean(), "h * float64", np.asarray(h * pc.vector(np.ones(1)))[0])
H = pc.matrix(np.array([[138.4]], np.float16)) * 3
print("float16 matrix: export", np.asarray(H)[0, 0], "| H + float32", np.asarray(H + pc.matrix(np.zeros((1, 1), np.float32)))[0, 0], "H * float64", np.asarray(H * pc.matrix(np.ones((1, 1))))[0, 0])
c = pc.vector(np.array([138.4 + 1j], np.complex64), dtype="complex_float16") * 3
print("complex_float16: export", np.asarray(c)[0], "c[0]", c[0], "| c.sum()", c.sum(), "c * float64", np.asarray(c * pc.vector(np.ones(1)))[0])
o = pc.vector(np.array([30000.0 + 0j], np.complex64), dtype="complex_float16") * 3   # 90000 overflows half: export inf
print("overflow: export", np.asarray(o)[0], "| o + float64 0", np.asarray(o + pc.vector(np.zeros(1)))[0], "o.sum()", o.sum())
