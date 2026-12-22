---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.solve

```python
pycauset.solve(a, b)
```

The solution X of `a @ X = b` (NumPy's `linalg.solve`).

NumPy's algorithm: LU with partial pivoting (the factorization of LAPACK `?getrf`, then
triangular solves) in the operands'
common LAPACK dtype. The factorization is `lu_factor(a)`'s and is remembered with `a`
(in RAM, up to 64 MB), so a second solve with the same matrix costs O(n²); for larger
matrices keep `lu_factor(a)` and call `lu_solve`. A triangular or diagonal `a` is one
triangular solve. Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is.

## Parameters

* **a** (*matrix or array-like*): Square.
* **b** (*vector, matrix or array-like*): The right-hand side (its rows = `a`'s).

## Returns

* **vector or matrix**: X, of `b`'s kind.

## Raises

* **numpy.linalg.LinAlgError**: `a` is not square or is singular. (An inf or nan in `a` or `b` is not an error: it spreads through the elimination, and which elements of the result it reaches can differ from NumPy's, whose kernels skip different zero products.)
* **ValueError**: `b`'s rows differ from `a`'s.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
b = pc.vector([1.0, 2.0])
x = pc.solve(A, b)
print(x)  # [0.1 0.6]
# b again
print(A @ x)  # [1. 2.]
B = pc.matrix([ [1.0, 0.0], [0.0, 1.0] ])
print(pc.solve(A, B))            # several right-hand sides: here the inverse
# [ [ 0.3 -0.1]
#   [-0.2  0.4]]
```

## See also

* [[docs/functions/pycauset.solve_triangular.md|pycauset.solve_triangular]]: one triangular solve
* [[docs/functions/pycauset.lstsq.md|pycauset.lstsq]]: the least-squares solution
* [[docs/functions/pycauset.inv.md|pycauset.inv]]: the inverse (solve is cheaper than inv(a) @ b)
* [[docs/functions/pycauset.lu.md|pycauset.lu]]: the LU decomposition with pivoting
* [[docs/functions/pycauset.cholesky.md|pycauset.cholesky]]: the Cholesky factor
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
