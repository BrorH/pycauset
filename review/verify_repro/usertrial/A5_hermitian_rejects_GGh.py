import pycauset as pc
import numpy as np
rng = np.random.default_rng(1)
g = rng.standard_normal((60, 60)) + 1j * rng.standard_normal((60, 60))
h = g @ g.conj().T                      # Hermitian up to rounding
print("max |imag diag| =", np.abs(np.diag(h).imag).max(), " max |h - h^H| =", np.abs(h - h.conj().T).max())
try: pc.hermitian(h)
except Exception as e: print("pc.hermitian(g @ g^H):", type(e).__name__, e)
s = np.array([[1.0, 2.0], [2.0 + 1e-6, 1.0]]); S = pc.symmetric(s); print("pc.symmetric accepts asymmetry 1e-6, keeps upper:", np.asarray(S).tolist())
