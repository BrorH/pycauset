---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.cho_factor

```python
pycauset.cho_factor(a, lower=False)
```

The Cholesky factorization of a Hermitian positive-definite `a`, `(c, lower)` (SciPy's
`linalg.cho_factor`).

`c` is the lower factor L, `a = L @ L.H`, when `lower` is true, else the upper factor
U = L.H, `a = U.H @ U` (SciPy's default). It is a `TriangularMatrix`: the other triangle is
0 (in SciPy's array it is left unspecified). Pass the pair to `cho_solve`. Only the lower
triangle of `a` is read, as `cholesky`. The factor is remembered with `a` (as `cholesky`'s).

## Parameters

* **a** (*matrix or array-like*): Square, Hermitian positive definite.
* **lower** (*bool*): Return L (true) or U (false, the default).

## Returns

* **tuple**: `(c, lower)`.

## Raises

* **numpy.linalg.LinAlgError**: Not positive definite, or not square.

## Examples

```python
import pycauset as pc

A = pc.symmetric([ [4.0, 2.0], [2.0, 3.0] ])
c, lower = pc.cho_factor(A)
print(c)                         # U, upper triangular
# [ [2.         1.        ]
#   [0.         1.41421356]]
print(pc.cho_solve((c, lower), pc.vector([2.0, 1.0])))
# [0.5 0. ]
```

## See also

* [[docs/functions/pycauset.cho_solve.md|pycauset.cho_solve]]: solve with the factorization
* [[docs/functions/pycauset.cholesky.md|pycauset.cholesky]]: the lower factor alone (NumPy's)
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
