"""Is NumPy's complex power on Windows the UCRT's cpow? (no build: ctypes into ucrtbase.dll)

Atlas-like operands (bases and exponents near 64 with small imaginary parts, real bases with
complex exponents, plain values): np.power against ucrtbase's cpow, bit for bit, and against
exp(b log a) (the engine's MSVC formula today) for scale.
"""
import ctypes
import sys

import numpy as np


class D(ctypes.Structure):
    _fields_ = [("re", ctypes.c_double), ("im", ctypes.c_double)]


ucrt = ctypes.CDLL("ucrtbase.dll")
ucrt.cpow.restype = D
ucrt.cpow.argtypes = [D, D]


def cpow(a, b):
    r = ucrt.cpow(D(a.real, a.imag), D(b.real, b.imag))
    return complex(r.re, r.im)


rng = np.random.default_rng(3)
vals = list(64 + (rng.integers(-16, 17, 400) / 16) + 1j * (rng.integers(-8, 9, 400) / 8))
vals += list(rng.standard_normal(400) * 3 + 1j * rng.standard_normal(400))
exps = vals[::-1] + [2.5, 1.5, -0.5, 0.5 + 0.5j, 1j]
same_np = same_fallback = total = 0
worst = []
for a in vals:
    for b in exps[:40]:
        a, b = complex(a), complex(b)
        with np.errstate(all="ignore"):
            n = complex(np.power(np.complex128(a), np.complex128(b)))
            f = complex(np.exp(np.complex128(b) * np.log(np.complex128(a))))
        u = cpow(a, b)
        total += 1
        same_np += (n == u) or (n != n and u != u)
        same_fallback += (n == f)
        if n != u and len(worst) < 5:
            worst.append((a, b, n, u))
print(f"{total} pairs: np.power == ucrtbase cpow bit for bit in {same_np}; == exp(b log a) in {same_fallback}")
for w in worst:
    print("  differs:", w)
sys.exit(0 if same_np == total else 1)
