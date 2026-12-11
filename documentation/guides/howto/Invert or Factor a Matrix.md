# Invert or factor a matrix

**Task:** the inverse of a matrix, its determinant, or one of the standard factorizations (LU, QR,
Cholesky, SVD).

## The inverse and the determinant

```python
import numpy as np
import pycauset as pc

A = pc.matrix([ [4.0, 7.0], [2.0, 6.0] ])
print(pc.inv(A))
# [[ 0.6 -0.7]
#  [-0.2  0.4]]
print(pc.det(A))        # 10.0
print(pc.slogdet(A))    # (1.0, 2.302585092994046)
```

`slogdet` returns the sign and the log of the absolute determinant, which stays finite where the
determinant itself overflows to `inf` or underflows to 0 (`pc.det(pc.identity(400) * 10.0)` is
`inf`, its true value 10^400 being past float64's 10^308; its `slogdet` is `(1.0, 921.03...)`).

The inverse keeps structure where it is exact. A diagonal matrix inverts to a `DiagonalMatrix`, an
upper triangular one to a `TriangularMatrix`:

```python
T = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
T[:, :] = np.array([ [1.0, 2.0, 3.0],
                     [0.0, 1.0, 4.0],
                     [0.0, 0.0, 1.0] ])
Ti = pc.inv(T)
print(type(Ti).__name__)    # TriangularMatrix
print(Ti)
# [[ 1. -2.  5.]
#  [ 0.  1. -4.]
#  [ 0.  0.  1.]]
print(type(pc.inv(pc.diag([2.0, 4.0]))).__name__)   # DiagonalMatrix
```

A singular matrix raises `numpy.linalg.LinAlgError`. For a singular or rectangular matrix use the
pseudoinverse:

```python
print(pc.pinv(pc.matrix([ [1.0, 2.0], [2.0, 4.0] ])))
# [[0.04 0.08]
#  [0.08 0.16]]
```

## Factorizations

```python
P, L, U = pc.lu(A)            # A = P @ L @ U
print(L)
# [[1.  0. ]
#  [0.5 1. ]]
print(U)
# [[4.  7. ]
#  [0.  2.5]]

Q, R = pc.qr(A)               # A = Q @ R, Q orthonormal
print(np.allclose(pc.to_numpy(Q @ R), pc.to_numpy(A)))   # True

S = pc.symmetric(np.array([ [4.0, 2.0], [2.0, 3.0] ]))
Lc = pc.cholesky(S)           # S = Lc @ Lc.T, S positive definite
print(Lc)
# [[2.         0.        ]
#  [1.         1.41421356]]

U_, s, Vh = pc.svd(A)         # A = U_ @ diag(s) @ Vh
print(s)                      # [10.19994217  0.98039772]
```

| function | gives | NumPy / SciPy equivalent |
|---|---|---|
| `lu(A)` | `(P, L, U)` | `scipy.linalg.lu` (NumPy has none) |
| `qr(A, mode=...)` | `(Q, R)` or `R` | `np.linalg.qr` |
| `cholesky(A)` | lower `L` | `np.linalg.cholesky` |
| `svd(A)`, `svdvals(A)` | `(U, s, Vh)`, `s` | `np.linalg.svd` |
| `eigh(A)`, `eig(A)` | eigenpairs | `np.linalg.eigh`, `np.linalg.eig` |

## Why

These are LAPACK's routines (`?getrf`, `?geqrf`, `?potrf`, `?gesdd`) called the way NumPy calls
them, so Q, R and the signs of the singular vectors match NumPy's. Every dtype is accepted:
integers and bool are factored in float64, float16 and float32 in float32. The factors of `lu`,
`qr` and `cholesky` come back as `DenseMatrix` objects (as in NumPy, they are dense arrays that
happen to be triangular). Prefer `solve` over `inv(A) @ b` when you only need one product with the
inverse.

The inverse is kept with the matrix as a derived value (while the matrix is in RAM and the
inverse is at most 64 MB), so `pc.inv(A)` a second time is free until `A` changes. For causal
sets, `pc.compute_k(C, a)` gives `C (aI + C)^-1` for a causal matrix as a `TriangularMatrix`, with no
inverse for you to form.

## See also

- [[docs/functions/pycauset.inv.md|pycauset.inv]],
  [[docs/functions/pycauset.pinv.md|pycauset.pinv]],
  [[docs/functions/pycauset.det.md|pycauset.det]],
  [[docs/functions/pycauset.slogdet.md|pycauset.slogdet]]
- [[docs/functions/pycauset.lu.md|pycauset.lu]],
  [[docs/functions/pycauset.qr.md|pycauset.qr]],
  [[docs/functions/pycauset.cholesky.md|pycauset.cholesky]],
  [[docs/functions/pycauset.svd.md|pycauset.svd]]
- [[docs/functions/pycauset.compute_k.md|pycauset.compute_k]]
- [[guides/howto/Solve a Linear System|Solve a linear system]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
