from _h import *
# pc.hermitian documents an isclose(rtol, atol) check, but the diagonal's imaginary part must be exactly 0.
h = np.array([[1 + 1e-17j, 2 + 1j], [2 - 1j, 3]])
show("hermitian, diagonal imag 1e-17", lambda: pc.hermitian(h))
show("hermitian, diagonal imag 1e-17, atol=1e-3", lambda: pc.hermitian(h, atol=1e-3))
show("hermitian, off-diagonal mismatch 1e-9 (accepted)", lambda: pc.hermitian(np.array([[1, 2 + 1j], [2 - 1j + 1e-9, 3]])))
rng = np.random.default_rng(0); a = rng.standard_normal((33, 33)) + 1j * rng.standard_normal((33, 33))
g = a @ a.conj().T     # mathematically Hermitian; BLAS leaves ~1e-16 imaginary parts on the diagonal
show("max |imag(diag(a @ a^H))|", lambda: float(np.abs(np.diag(g).imag).max()))
show("pc.hermitian(a @ a.conj().T)", lambda: type(pc.hermitian(g)).__name__)
