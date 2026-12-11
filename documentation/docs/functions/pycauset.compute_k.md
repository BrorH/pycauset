---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.compute_k

```python
pycauset.compute_k(matrix, a)
```

K = C (aI + C)^-1 for a causal matrix C and a scalar a, without forming the inverse.

A column-wise back substitution over C's bits; K is strictly upper triangular like C.

## Parameters

* **matrix** (*TriangularMatrix*): The causal matrix C (dtype bool, strictly upper triangular; `C.T` gives the transposed K).
* **a** (*float*): The scalar a (non-zero).

## Returns

* **TriangularMatrix**: K, float64.

## Raises

* **TypeError**: `matrix` is not a bool `TriangularMatrix` (`2 * C` is int8), or `a` is not a real number.
* **ValueError**: A bool triangle with a diagonal (a principal window such as `C[1:5, 1:5]` is a causal matrix and is accepted), or `a` is inf or nan.
* **numpy.linalg.LinAlgError**: `a == 0` (aI + C is singular).

## Examples

```python
import numpy as np
import pycauset as pc

C = pc.causal_matrix(6, seed=3)
K = pc.compute_k(C, 2.0)
c = np.asarray(C).astype(float)
np.testing.assert_allclose(np.asarray(K), c @ np.linalg.inv(2.0 * np.eye(6) + c), atol=1e-12)
```

## See also

* [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: the Pauli-Jordan matrix of a causal set
* [[docs/functions/pycauset.inv.md|pycauset.inv]]: the matrix inverse
* [[docs/functions/pycauset.solve_triangular.md|pycauset.solve_triangular]]: one triangular solve
* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: a bit-packed strictly upper triangular matrix
* [[guides/Pauli-Jordan.md|Pauli-Jordan]]
