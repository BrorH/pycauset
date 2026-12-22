"""Test matrices for the linear algebra proof: the hard ones, by family.

Every family is a function `(n, rng, complex_) -> float64 or complex128 array`; `FAMILIES` maps
a name to it and to what the matrix is good for (TAGS). The proof casts the array to the dtype
under test. The families are the standard stress set (Higham, *Accuracy and Stability of
Numerical Algorithms*, ch. 28): prescribed singular values up to the dtype's limit, Hilbert,
Vandermonde, Kahan, the growth-factor matrix of partial pivoting, badly scaled rows and
columns, clustered and repeated eigenvalues, non-normal matrices, rank-deficient ones, and the
project's own: a causal matrix's commutator C - C^T (real skew-symmetric, exactly singular for
odd n).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def haar(n: int, rng, complex_: bool) -> np.ndarray:
    """A random orthogonal / unitary matrix (QR of a Gaussian, signs fixed)."""
    z = rng.standard_normal((n, n))
    if complex_:
        z = z + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def randsvd(n, rng, complex_, kappa: float, mode: str = "geometric", m: int | None = None) -> np.ndarray:
    """U diag(s) V^H with singular values from 1 down to 1 / kappa."""
    m = m or n
    k = min(m, n)
    if mode == "geometric":
        s = kappa ** (-np.arange(k) / max(k - 1, 1))
    elif mode == "one_small":
        s = np.ones(k)
        s[-1] = 1 / kappa
    else:  # one large
        s = np.full(k, 1 / kappa)
        s[0] = 1
    u, v = haar(m, rng, complex_), haar(n, rng, complex_)
    return (u[:, :k] * s) @ v[:k, :]


def _c(a, rng, complex_):
    return a + 1j * rng.permutation(a.ravel()).reshape(a.shape) if complex_ else a


def gaussian(n, rng, complex_):
    return _c(rng.standard_normal((n, n)), rng, complex_)


def hilbert(n, rng, complex_):
    i = np.arange(1, n + 1)
    return 1.0 / (i[:, None] + i[None, :] - 1)


def vandermonde(n, rng, complex_):
    return np.vander(np.linspace(0.5, 1.5, n), increasing=True)


def kahan(n, rng, complex_):
    s, c = np.sin(1.2), np.cos(1.2)
    r = np.triu(-c * np.ones((n, n)), 1) + np.eye(n)
    return (s ** np.arange(n))[:, None] * r


def growth(n, rng, complex_):
    """Wilkinson's worst case for partial pivoting: element growth 2^(n - 1)."""
    a = np.eye(n) - np.tril(np.ones((n, n)), -1)
    a[:, -1] = 1
    return a


def graded(n, rng, complex_):
    """Rows and columns scaled over 16 decades."""
    d1 = 10.0 ** rng.uniform(-8, 8, n)
    d2 = 10.0 ** rng.uniform(-8, 8, n)
    return d1[:, None] * gaussian(n, rng, complex_) * d2[None, :]


def tiny(n, rng, complex_):
    return gaussian(n, rng, complex_) * 1e-30


def huge(n, rng, complex_):
    return gaussian(n, rng, complex_) * 1e30


def _hermitian(n, rng, complex_, eigenvalues):
    q = haar(n, rng, complex_)
    a = (q * eigenvalues) @ q.conj().T
    return (a + a.conj().T) / 2


def hpd(n, rng, complex_, kappa=1e3):
    return _hermitian(n, rng, complex_, kappa ** (-np.arange(n) / max(n - 1, 1)))


def indefinite(n, rng, complex_):
    lam = np.concatenate([np.geomspace(1e-8, 1, n - n // 2), -np.geomspace(1e-8, 1, n // 2)])
    return _hermitian(n, rng, complex_, lam)


def clustered(n, rng, complex_):
    """Eigenvalues in three tight clusters (eigenvectors ill-conditioned, eigenvalues not)."""
    lam = np.repeat([1.0, 2.0, 3.0], -(-n // 3))[:n] + 1e-13 * rng.standard_normal(n)
    return _hermitian(n, rng, complex_, lam)


def repeated(n, rng, complex_):
    """Exactly repeated eigenvalues: a projector plus twice its complement."""
    lam = np.where(np.arange(n) < n // 2, 1.0, 2.0)
    return _hermitian(n, rng, complex_, lam)


def wilkinson(n, rng, complex_):
    """Wilkinson's W_n+: pairs of eigenvalues that agree to many digits."""
    m = (n - 1) / 2
    return np.diag(np.abs(np.arange(n) - m)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)


def grcar(n, rng, complex_):
    return np.triu(np.tril(np.ones((n, n)), 3)) - np.diag(np.ones(n - 1), -1)


def frank(n, rng, complex_):
    i = np.arange(n)
    a = np.minimum.outer(n - i, n - i).astype(float)
    return np.triu(a, -1)


def jordanish(n, rng, complex_):
    """Triangular with a constant diagonal: one defective eigenvalue."""
    return np.triu(_c(rng.standard_normal((n, n)), rng, complex_), 1) + 2 * np.eye(n)


def causal_commutator(n, rng, complex_):
    """C - C^T of a random causal matrix (a sprinkling's link structure, transitively closed)."""
    c = np.triu(rng.random((n, n)) < 3.0 / max(n, 3), 1)
    for k in range(n):  # transitive closure in the sprinkling's order
        c |= np.outer(c[:, k], c[k, :])
    c = c.astype(float)
    return c - c.T


def skew(n, rng, complex_):
    a = rng.standard_normal((n, n))
    return a - a.T


def rank_deficient(n, rng, complex_):
    r = max(1, n // 3)
    return _c(rng.standard_normal((n, r)), rng, complex_) @ _c(rng.standard_normal((r, n)), rng, complex_)


def triangular_bad(n, rng, complex_):
    """Upper triangular, diagonal over ten decades."""
    return np.triu(gaussian(n, rng, complex_), 1) + np.diag(10.0 ** rng.uniform(-5, 5, n))


@dataclass(frozen=True)
class Family:
    name: str
    make: Callable
    tags: frozenset  # general | hpd | hermitian | skew | triangular | singular | scaled | nonnormal

    def __call__(self, n: int, seed: int, complex_: bool = False) -> np.ndarray:
        return np.asarray(self.make(n, np.random.default_rng([seed, n]), complex_))


def _f(name, make, *tags):
    return Family(name, make, frozenset(tags))


def kappas(single: bool):
    """Condition numbers up to the precision's limit (past it a matrix is singular to rounding)."""
    return (1e2, 1e4, 1e6) if single else (1e2, 1e6, 1e10, 1e14)


FAMILIES: dict[str, Family] = {f.name: f for f in [
    _f("gaussian", gaussian, "general"),
    *[_f(f"randsvd_{k:.0e}", lambda n, r, c, k=k: randsvd(n, r, c, k), "general", f"kappa{k:.0e}")
      for k in (1e2, 1e4, 1e6, 1e10, 1e14)],
    _f("one_small_1e12", lambda n, r, c: randsvd(n, r, c, 1e12, "one_small"), "general", "kappa1e+12"),
    _f("one_large_1e12", lambda n, r, c: randsvd(n, r, c, 1e12, "one_large"), "general", "kappa1e+12"),
    _f("hilbert", hilbert, "general", "hpd_exact", "hermitian", "real"),
    _f("vandermonde", vandermonde, "general", "real"),
    _f("kahan", kahan, "general", "triangular", "real"),
    _f("growth", growth, "general", "real", "growth"),
    _f("graded", graded, "general", "scaled"),
    _f("tiny", tiny, "general", "scaled"),
    _f("huge", huge, "general", "scaled"),
    _f("hpd_1e3", hpd, "hpd", "hermitian", "general"),
    _f("hpd_1e10", lambda n, r, c: hpd(n, r, c, 1e10), "hpd", "hermitian", "general", "kappa1e+10"),
    _f("indefinite", indefinite, "hermitian", "general"),
    _f("clustered", clustered, "hermitian", "hpd", "general"),
    _f("repeated", repeated, "hermitian", "hpd", "general"),
    _f("wilkinson", wilkinson, "hermitian", "general", "real"),
    _f("grcar", grcar, "general", "nonnormal", "real"),
    _f("frank", frank, "general", "nonnormal", "real"),
    _f("jordanish", jordanish, "general", "nonnormal", "triangular"),
    _f("triangular_bad", triangular_bad, "general", "triangular", "scaled"),
    _f("skew", skew, "skew", "general", "real"),
    _f("causal_commutator", causal_commutator, "skew", "singular", "real"),
    _f("rank_deficient", rank_deficient, "singular"),
]}
