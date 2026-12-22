---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.lu

```python
pycauset.lu(a)
```

The LU decomposition with partial pivoting, `a = L[p] @ U` (SciPy's `linalg.lu` with
`p_indices=True`; NumPy has none).

A singular matrix still factors (U has a zero on its diagonal). Every dtype, structure and
view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is.
The factorization of LAPACK `?getrf` (a recursive LU on OpenBLAS products).

## Parameters

* **a** (*matrix or array-like*): m x n (k = min(m, n)).

## Returns

* **tuple**: `(p, L, U)`: p the permutation as m row indices (an int64 vector: row i of `a` is row `p[i]` of `L @ U`), L m x k unit lower triangular, U k x n upper triangular; a square L or U is a `TriangularMatrix`.

## Notes

The permutation is returned as indices, not as SciPy's default dense m x m matrix `P`
(`P[i, p[i]] = 1`): that matrix holds m^2 numbers for m pieces of information (1.15 GB at
m = 12,000).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
p, L, U = pc.lu(A)
print(p)                         # the rows were swapped (partial pivoting)
# [1 0]
print(L)
# [ [1.         0.        ]
#   [0.33333333 1.        ]]
print(U)
# [ [3.         4.        ]
#   [0.         0.66666667]]
print((L @ U)[p])                # A again
# [ [1. 2.]
#   [3. 4.]]
```

## See also

* [[docs/functions/pycauset.solve.md|pycauset.solve]]: the solution of a @ x = b
* [[docs/functions/pycauset.det.md|pycauset.det]]: the determinant
* [[docs/functions/pycauset.slogdet.md|pycauset.slogdet]]: sign and log of the determinant (no overflow)
* [[docs/functions/pycauset.qr.md|pycauset.qr]]: the QR decomposition
* [[docs/functions/pycauset.cholesky.md|pycauset.cholesky]]: the Cholesky factor
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
