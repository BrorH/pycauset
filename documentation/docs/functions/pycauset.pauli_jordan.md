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

* **c** (*CausalSet or causal matrix*): The causal set, or its causal matrix: a strictly upper triangular bool `TriangularMatrix` (time-ordered), as `c.C` and `pc.causal_matrix(data)` give.
* **d** (*int, optional*): The spacetime dimension, 2 or 4. Default: the set's spacetime's (2 for a bare matrix).
* **density** (*float, optional*): ρ for d = 4, positive and finite; given with d = 2 it raises ValueError (the 2D formula has no density). Default: a sprinkled set's `density`; required for a bare matrix and for a set built from a matrix (its `c.density` is only n over its region's volume, not a sprinkling density).

## Returns

* **AntiSymmetricMatrix**: iΔ, complex128: `0.5j * (C - C.T)` in 2D, `1j * a * (L - L.T)` with `a = sqrt(density) / (2 pi sqrt(6))` in 4D.

## Raises

* **TypeError**: `c` is neither a CausalSet nor a causal matrix (a dense or float matrix, a transposed or diagonal triangle, a NumPy array), or `density` is not a real number.
* **ValueError**: For another dimension (the massless propagator is known in 2 and 4), d = 4 without a density, a density given with d = 2, or a density that is not positive and finite.

## Examples

```python
import numpy as np
import pycauset as pc

c = pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1)
iD = pc.pauli_jordan(c)
C = np.asarray(c.C).astype(int)    # NumPy has no bool subtraction
assert np.allclose(np.asarray(iD), 0.5j * (C - C.T))
w, V = pc.eigh(iD, k=4)            # the 4 eigenpairs of largest magnitude: l1, -l1, l2, -l2
```

## See also

* [[docs/functions/pycauset.causet.md|pycauset.causet]]: a causal set from a causal matrix or a poset string
* [[docs/functions/pycauset.eigh.md|pycauset.eigh]]: eigenpairs of a symmetric or Hermitian matrix
* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: eigenvalues of a symmetric or Hermitian matrix
* [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]: the k largest eigenvalues of a skew-symmetric matrix
* [[docs/functions/pycauset.compute_k.md|pycauset.compute_k]]: K = C (aI + C)^-1 without forming the inverse
* [[guides/Pauli-Jordan.md|Pauli-Jordan]]
