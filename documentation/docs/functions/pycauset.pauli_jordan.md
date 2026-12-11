---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.pauli_jordan

```python
pycauset.pauli_jordan(c, d=None, density=None)
```

The Pauli-Jordan matrix iΔ = i (K_R - K_A) of a causal set (Pauli-Jordan guide).

The commutator of a free massless scalar field on the set; its eigendecomposition gives the
Sorkin-Johnston vacuum. The retarded propagator K_R is (1/2) C in 2 dimensions and
√ρ / (2π√6) L in 4 (S. Johnston, 2008 and 2009; C the causal matrix, L the link matrix, ρ the
sprinkling density), K_A = K_R^T. The result is a lazy complex128 view over the bits of C (2D)
or L (4D): building it costs nothing, its products with vectors run on the bits, and the
eigensolvers take it as it is: `eigvalsh(iD)` / `eigh(iD)` for every eigenpair (in RAM), and
`eigvalsh(iD, k=10)` / `eigh(iD, k=10)` for the 10 of largest magnitude, out of core (the
bits are read through products only). (`eigvals_arnoldi`, `eigvals_skew` and `eig_skew` take
it too and return `1j` times their values for the real `Δ`: a pair -λ first.)

## Parameters

* **c** (*CausalSet or causal matrix*): The causal set, or its causal matrix (a bool `TriangularMatrix`, time-ordered).
* **d** (*int, optional*): The spacetime dimension, 2 or 4. Default: the set's spacetime's (2 for a bare matrix).
* **density** (*float, optional*): ρ for d = 4. Default: the set's `density`; required for a bare matrix in 4D.

## Returns

* **AntiSymmetricMatrix**: iΔ, complex128: `0.5j * (C - C.T)` in 2D, `1j * a * (L - L.T)` with `a = sqrt(density) / (2 pi sqrt(6))` in 4D.

## Raises

* **ValueError**: For another dimension (the massless propagator is known in 2 and 4), or d = 4 without a density.

## Examples

```python
>>> import pycauset as pc, numpy as np
>>> c = pc.causet(n=200, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=1)
>>> iD = pc.pauli_jordan(c)
>>> np.allclose(np.asarray(iD), 0.5j * (np.asarray(c.C) - np.asarray(c.C).T))
True
>>> w, V = pc.eigh(iD, k=4)          # the 4 eigenpairs of largest magnitude: l1, -l1, l2, -l2
```
