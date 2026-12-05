# close() then an element read of a Symmetric / AntiSymmetric / Hermitian matrix: access violation
# (dense, triangular, causal, bool raise ValueError "operation on a closed matrix or vector").
#   python r06_closed_symmetric_crash.py sym|asym|herm|diag read|write|str
import sys, numpy as np
import pycauset as pc
cls, op = sys.argv[1], sys.argv[2]
a = np.arange(1.0, 17.0).reshape(4, 4)
S = {"sym": lambda: pc.symmetric(a + a.T), "asym": lambda: pc.antisymmetric(a - a.T),
     "herm": lambda: pc.hermitian(a + a.T + 1j * (a - a.T)), "diag": lambda: pc.diag(pc.vector(a[0]))}[cls]()
S.close()
print("closed; now", op, flush=True)
try:
    if op == "read": print(S[1, 1])
    elif op == "write": S[1, 1] = 5.0; print("write accepted")
    else: print(str(S))
except Exception as e: print("raised", type(e).__name__, e)
