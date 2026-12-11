# Compute the Pauli-Jordan spectrum of a large causal set

**Task:** the largest eigenvalues (and eigenvectors) of the Pauli-Jordan matrix iΔ of a causal
set with tens of thousands of elements or more, the input to the Sorkin-Johnston vacuum.

## The top of the spectrum

```python
import time

import numpy as np
import pycauset as pc

c = pc.causet(n=20000, seed=1)       # 2D diamond
iD = pc.pauli_jordan(c)              # i (K_R - K_A) = 0.5j * (C - C.T)
print(type(iD).__name__, iD.dtype, iD.is_lazy)   # AntiSymmetricMatrix complex_float64 True

t0 = time.perf_counter()
w = pc.eigvalsh(iD, k=10)            # the 10 of largest magnitude
elapsed = time.perf_counter() - t0   # about 0.6 s on a 10-core Windows PC
print(np.round(pc.to_numpy(w), 1))
# [ 4254.9 -4254.9  1597.9 -1597.9  1088.3 -1088.3   796.9  -796.9   645.4
#   -645.4]
```

The eigenvalues of iΔ come in pairs ±λ (iΔ is i times a real antisymmetric matrix), so `k=10`
gives five pairs, the positive one of each pair first.

`iD` costs nothing to build: it is a lazy view over the 25 MB of causal bits, where the dense
complex128 matrix would take 6.4 GB. The solver reads it only through products with vectors.

## With eigenvectors

The Sorkin-Johnston two-point function is the positive part of iΔ, the sum of λ v v† over the
positive eigenvalues λ and their eigenvectors v:

```python
w4, V = pc.eigh(iD, k=4)
print(V.shape, V.dtype)              # (20000, 4) complex_float64
```

## In 4 dimensions

In 4D the retarded propagator is built from the links, scaled by the sprinkling density, which a
sprinkled set knows:

```python
c4 = pc.causet(n=4000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=3)
iD4 = pc.pauli_jordan(c4)            # 1j * a * (L - L.T), a = sqrt(density) / (2 pi sqrt(6))
print(np.round(pc.to_numpy(pc.eigvalsh(iD4, k=4)), 3))
# [ 1085.705 -1085.705   606.517  -606.517]
```

A set built from a matrix alone has no density: pass `density=` yourself.

## Checking against the whole spectrum

For a set small enough for a dense solve, the top-k values are the largest of the full spectrum:

```python
s = pc.causet(n=1000, seed=1)
iDs = pc.pauli_jordan(s)
full = pc.to_numpy(pc.eigvalsh(iDs))          # every eigenvalue, ascending (LAPACK)
top = pc.to_numpy(pc.eigvalsh(iDs, k=6))
print(np.round(top, 3))   # [ 213.977 -213.977   79.979  -79.979   54.065  -54.065]
print(np.allclose(np.sort(np.abs(top)), np.sort(np.abs(full))[-6:]))   # True
```

## How far it goes

![Time and memory of the Pauli-Jordan top 10 as n grows](../../docs/assets/figures/howto_pj_scaling.png)

On the left, the time to sprinkle a 2D set and to get its 10 largest eigenvalues, in RAM on a
10-core Windows PC, with BENCHMARKS.md's out-of-core run at n = 10^6 (a 62.5 GB file, 344 s). On
the right, why the dense route stops early: the dense complex128 matrix passes 32 GB of RAM near
n = 45,000, while the bits reach that size only at n = 700,000, and past it they are simply a file.

## Why

The full spectrum, `pc.eigvalsh(iD)` without `k`, writes iΔ out densely and calls LAPACK's
`?heevd`, at NumPy's speed and with NumPy's memory: about 16 n^2 bytes, plus LAPACK's workspace.
Physics usually needs the top of the spectrum. With `k`, a block Krylov-Schur solver reads iΔ
only through products over the causal bits. From 32,768 elements it multiplies four vectors per
pass, at about the cost of one product, and 15 to 17 passes find the ten largest eigenvalues of
a 4D set. Every returned pair is checked with a
fresh product against the tolerance (`tol`, 1e-6 relative by default).

!!! warning "Regular orders"
    A highly regular order (a lattice, a product order) has eigenvalues repeated exactly, and a
    Krylov solver can return fewer copies than there are, with no error. Sprinkled sets in
    practice do not. For a regular order use the full spectrum.

## See also

- [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]],
  [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]],
  [[docs/functions/pycauset.eigh.md|pycauset.eigh]]
- [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]],
  [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]
- [[guides/howto/Eigenvalues|Get the eigenvalues of a matrix]]
- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]
