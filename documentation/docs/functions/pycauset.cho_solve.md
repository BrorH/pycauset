---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.cho_solve

```python
pycauset.cho_solve(c_and_lower, b)
```

The solution x of `a @ x = b` from `cho_factor(a)` (SciPy's `linalg.cho_solve`).

Two triangular solves, O(n²) for each column of `b`. Only the triangle of `c` that
`lower` names is read, so a full matrix with the factor in that triangle works too.

## Parameters

* **c_and_lower** (*tuple*): `(c, lower)` from `cho_factor`.
* **b** (*vector, matrix or array-like*): The right-hand side (its rows = `c`'s).

## Returns

* **vector or matrix**: x, of `b`'s kind, in the common LAPACK dtype of `c` and `b`.

## Examples

```python
import pycauset as pc

A = pc.symmetric([ [4.0, 2.0], [2.0, 3.0] ])
print(pc.cho_solve(pc.cho_factor(A), pc.vector([6.0, 5.0])))
# [1. 1.]
```

## See also

* [[docs/functions/pycauset.cho_factor.md|pycauset.cho_factor]]: the factorization
* [[docs/functions/pycauset.lu_solve.md|pycauset.lu_solve]]: the same with an LU factor
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
