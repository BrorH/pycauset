from _h import *
import os
# The docs say qr gives the factorization "with NumPy's signs". For complex matrices R's diagonal sign differs in ~8% of random cases.
a = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r16_matrix.npy"))   # complex64 2x2 Hermitian (diagonal imag parts are -0.0)
show("a", lambda: a)
Q, R = pc.qr(pc.matrix(a))
show("pc R", lambda: R)
show("np R", lambda: np.linalg.qr(a)[1])
show("pc Q @ R == a", lambda: bool(np.allclose(np.asarray(Q) @ np.asarray(R), a, atol=1e-4)))
rng = np.random.default_rng(0); diff = tot = 0
for i in range(1000):
    n = int(rng.integers(2, 5)); x = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    for m in ((x @ x.conj().T).astype(np.complex64), x):
        Rp = np.asarray(pc.qr(pc.matrix(m))[1]); Rn = np.linalg.qr(m)[1]; tot += 1
        diff += not np.allclose(Rp, Rn, atol=1e-3 * np.abs(Rn).max())
print("random complex64 matrices whose R differs from NumPy's:", diff, "of", tot)
