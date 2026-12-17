---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.qr

```python
pycauset.qr(a, mode='reduced')
```

The QR decomposition `a = Q R` (NumPy's `linalg.qr`).

NumPy's routine on NumPy's layout (`?geqrf` + `?orgqr` / `?ungqr` on a column-major copy), so
Q and R are NumPy's, signs included, also past a pivot that is 0 to rounding (where the sign
of the next reflector follows the sign of a zero). R's diagonal is real. A `DiagonalMatrix`
or `IdentityMatrix` is answered from its diagonal (LAPACK's reflectors of it: Q the identity
for real pivots), Q and R in its class.
Every dtype, structure and view, in NumPy's LAPACK dtype:
integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is.

## Parameters

* **a** (*matrix or array-like*): Any shape (m x n; k = min(m, n)).
* **mode** (*str*): `'reduced'`: Q m x k, R k x n; `'complete'`: Q m x m, R m x n; `'r'`: R only. NumPy's `'raw'` is not offered.

## Returns

* **tuple or matrix**: `(Q, R)`, or R for `mode='r'`; a square R is a `TriangularMatrix`.

## Raises

* **ValueError**: Another mode.

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
Q, R = pc.qr(A)
print(R)                         # upper triangular
# [ [-3.16227766 -4.42718872]
#   [ 0.         -0.63245553]]
# Q has orthonormal columns
print(pc.norm(Q.T @ Q - pc.identity(2)) < 1e-12)  # True
```

## See also

* [[docs/functions/pycauset.lu.md|pycauset.lu]]: the LU decomposition with pivoting
* [[docs/functions/pycauset.lstsq.md|pycauset.lstsq]]: the least-squares solution
* [[docs/functions/pycauset.svd.md|pycauset.svd]]: the singular value decomposition
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
