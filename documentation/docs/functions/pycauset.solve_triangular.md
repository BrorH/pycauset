---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.solve_triangular

```python
pycauset.solve_triangular(a, b)
```

The solution X of `a @ X = b` for a triangular, diagonal or identity `a`: one triangular solve.

`a` is a `TriangularMatrix` (or a view of one, such as its transpose), a `DiagonalMatrix` or an
`IdentityMatrix`. The answer is `solve(a, b)`'s, which recognises the structure too: O(n^2) per
right-hand side (`?trsm`), in NumPy's LAPACK dtype.

## Parameters

* **a** (*TriangularMatrix, DiagonalMatrix or IdentityMatrix*): The triangle.
* **b** (*vector or matrix*): The right-hand side.

## Returns

* **vector or matrix**: X, of `b`'s kind.

## Raises

* **ValueError**: Another class of `a` (use `solve`).
* **numpy.linalg.LinAlgError**: A zero on the diagonal (every strictly triangular matrix).

## Examples

```python
import pycauset as pc

A = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
A[0, 0], A[1, 1], A[2, 2], A[0, 2] = 1.0, 2.0, 4.0, 1.0
x = pc.solve_triangular(A, pc.vector([1.0, 2.0, 3.0]))
assert abs(x[2] - 0.75) < 1e-15
```

## See also

* [[docs/functions/pycauset.solve.md|pycauset.solve]]: the solution of a @ x = b
* [[docs/functions/pycauset.inv.md|pycauset.inv]]: the matrix inverse
* [[docs/functions/pycauset.lu.md|pycauset.lu]]: the LU decomposition with pivoting
* [[docs/functions/pycauset.cholesky.md|pycauset.cholesky]]: the Cholesky factor
