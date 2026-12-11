# Rectangular matrices

A dense matrix can have any shape `(rows, cols)`, in every dtype. The structured classes are
square by definition (a triangle, a symmetric matrix and a diagonal need one), with one
exception: an identity can be rectangular. This page lists what takes a rectangular matrix and
what needs a square one.

```python
import pycauset as pc
import numpy as np

rng = np.random.default_rng(0)
A = pc.matrix(rng.standard_normal((4, 2)))
print(A.shape, A.T.shape, A.rows(), A.cols())   # (4, 2) (2, 4) 4 2

print(pc.identity((2, 3)))
# [[1. 0. 0.]
#  [0. 1. 0.]]
```

`A.T` of a rectangular matrix is a view with the swapped shape; nothing is copied.

## What takes a rectangular matrix

* **Making one**: `pc.zeros((rows, cols))`, `ones`, `empty`, `pc.matrix(data)` with 2-D data of
  any shape, `pc.identity((rows, cols))` (also `pc.I(rows, cols)` and
  `pc.IdentityMatrix(rows, cols)`): ones on the diagonal up to `min(rows, cols)`.
* **Products**: `(m, k) @ (k, n)` gives `(m, n)`; a vector on either side as in NumPy.
* **Element-wise arithmetic, comparisons, bitwise `& | ^`**: NumPy's broadcasting. Equal shapes,
  a `(1, n)` or `(m, 1)` matrix, or a 1-D vector (taken as a row) on either side; other pairs
  raise `ValueError`.
* **Linear algebra**: `svd`, `svdvals`, `qr`, `lu`, `lstsq`, `pinv`, `matrix_rank`, `norm`,
  `cond` and `trace`.
* **Interop and files**: `np.asarray(A)` has `A`'s shape; `pc.save` and `pc.load` keep the shape
  and the transpose flag.

```python
print((A + pc.vector([1.0, 2.0])).shape)       # (4, 2)   (a row, broadcast)
print((A + pc.matrix(np.ones((4, 1)))).shape)  # (4, 2)   (a column, broadcast)
try:
    A + pc.matrix(np.ones((3, 2)))
except ValueError as e:
    print(e)    # add: operands could not be broadcast together with shapes (4,2) and (3,2)

U, s, Vh = pc.svd(A)
print(U.shape, s.shape, Vh.shape)              # (4, 4) (2,) (2, 2)
Q, R = pc.qr(A)
print(Q.shape, R.shape)                        # (4, 2) (2, 2)
print(pc.matrix_rank(A), pc.pinv(A).shape)     # 2 (2, 4)

x = pc.lstsq(A, pc.vector([1.0, 2.0, 3.0, 4.0]))
print(type(x).__name__, x.shape)               # DenseVector (2,)
```

`svd` returns NumPy's full `U` (4 x 4 here), and `qr` NumPy's reduced `Q`.
`lstsq` returns the solution only, not NumPy's residuals, rank and singular values
([[guides/Differences from NumPy|Differences from NumPy]]).

## What needs a square matrix

These raise `numpy.linalg.LinAlgError` for a rectangular matrix, as NumPy does:

* `det`, `slogdet`, `inv`, `solve` (its `A`), `matrix_power`, `cholesky`;
* the eigenvalue functions: `eig`, `eigvals`, `eigh`, `eigvalsh`, with or without `k`.

```python
try:
    pc.det(A)
except np.linalg.LinAlgError:
    print("LinAlgError")                       # LinAlgError
```

These classes are square-only (their constructors take one size `n`): `TriangularMatrix`
(causal matrices too), `DiagonalMatrix`, `SymmetricMatrix`, `AntiSymmetricMatrix`,
`HermitianMatrix`, `SkewHermitianMatrix`.

## See also

- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
- [[docs/functions/pycauset.identity.md|pycauset.identity]]
- [[docs/functions/pycauset.lstsq.md|pycauset.lstsq]]
- [[docs/functions/pycauset.svd.md|pycauset.svd]]
- [[internals/Square-only Assumptions|Square-only Assumptions]]
