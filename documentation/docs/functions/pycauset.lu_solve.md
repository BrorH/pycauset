---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.lu_solve

```python
pycauset.lu_solve(lu_and_piv, b, trans=0)
```

The solution x of `a @ x = b` from `lu_factor(a)` (SciPy's `linalg.lu_solve`).

Two triangular solves and the row interchanges: O(n²) for each column of `b`, with no
factorization. `trans` picks the system: 0 solves `a @ x = b`, 1 `a.T @ x = b`, 2
`a.H @ x = b`. A zero on U's diagonal (a singular `a`) gives inf
or nan, as SciPy's; `solve` raises instead.

## Parameters

* **lu_and_piv** (*tuple*): `(lu, piv)` from `lu_factor`.
* **b** (*vector, matrix or array-like*): The right-hand side (its rows = `lu`'s).
* **trans** (*{0, 1, 2}*): Which system to solve.

## Returns

* **vector or matrix**: x, of `b`'s kind, in the common LAPACK dtype of `lu` and `b`.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
f = pc.lu_factor(A)
print(pc.lu_solve(f, pc.vector([1.0, 2.0])))           # as pc.solve(A, b)
# [0.1 0.6]
print(pc.lu_solve(f, pc.vector([1.0, 2.0]), trans=1))  # A.T @ x = b
# [-0.1  0.7]
```

## See also

* [[docs/functions/pycauset.lu_factor.md|pycauset.lu_factor]]: the factorization
* [[docs/functions/pycauset.solve.md|pycauset.solve]]: factor and solve in one call
* [[docs/functions/pycauset.cho_solve.md|pycauset.cho_solve]]: the same with a Cholesky factor
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
