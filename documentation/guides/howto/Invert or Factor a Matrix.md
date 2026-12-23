# Invert or factor a matrix

The inverse of a matrix, its determinant, or one of the standard factorizations: LU, QR,
Cholesky, SVD.

## The inverse and the determinant

[`pc.inv`](../../docs/functions/pycauset.inv.md) and
[`pc.det`](../../docs/functions/pycauset.det.md) work as in NumPy:

```pycon
>>> import pycauset as pc
>>> A = pc.matrix([ [4.0, 7.0], [2.0, 6.0] ])
>>> pc.inv(A)
DenseMatrix([[ 0.6, -0.7],
             [-0.2,  0.4]], dtype=float64)
>>> pc.det(A)
10.0
```

A large determinant overflows to `inf` and a small one underflows to 0. The matrix below has
determinant 10^400, more than a `float64` can hold.
[`pc.slogdet`](../../docs/functions/pycauset.slogdet.md) gives the sign and the logarithm of the
absolute value instead, which stay finite:

```pycon
>>> big = pc.diag([1e200, 1e200])
>>> pc.det(big)
inf
>>> pc.slogdet(big)
(1.0, 921.03...)
```

The inverse of a [`DiagonalMatrix`](../../docs/classes/matrix/pycauset.DiagonalMatrix.md) is
diagonal, and that of a [`TriangularMatrix`](../../docs/classes/matrix/pycauset.TriangularMatrix.md)
is triangular, and PyCauset returns them as such
([[guides/howto/Build a Structured Matrix|Build a matrix with a structure]]):

```pycon
>>> pc.inv(pc.diag([2.0, 4.0]))
DiagonalMatrix([[0.5 , 0.  ],
                [0.  , 0.25]], dtype=float64)
>>> T = pc.TriangularMatrix(3, has_diagonal=True)
>>> T[:, :] = [ [1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [0.0, 0.0, 1.0] ]
>>> pc.inv(T)
TriangularMatrix([[ 1., -2.,  5.],
                  [ 0.,  1., -4.],
                  [ 0.,  0.,  1.]], dtype=float64)
```

A singular matrix has no inverse, and `inv` raises `numpy.linalg.LinAlgError`, as NumPy does.
For a singular or rectangular matrix, [`pc.pinv`](../../docs/functions/pycauset.pinv.md) gives
the pseudoinverse:

```pycon
>>> pc.pinv(pc.matrix([ [1.0, 2.0], [2.0, 4.0] ]))
DenseMatrix([[0.04, 0.08],
             [0.08, 0.16]], dtype=float64)
```

To solve `A.dot(x) == b`, use [`pc.solve`](../../docs/functions/pycauset.solve.md) rather than
the inverse: it is cheaper and more accurate
([[guides/howto/Solve a Linear System|Solve a linear system]]).

## Factorizations

Each factorization returns its factors, and multiplying them back gives the matrix. (`L @ U` is
the same product as `L.dot(U)`.) [`pc.lu`](../../docs/functions/pycauset.lu.md) gives `A = L[p] U`:
the rows of `L U` in the order of the row indices `p`:

```pycon
>>> p, L, U = pc.lu(A)
>>> p
DenseVector([0, 1], dtype=int64)
>>> L
TriangularMatrix([[1. , 0. ],
                  [0.5, 1. ]], dtype=float64)
>>> U
TriangularMatrix([[4. , 7. ],
                  [0. , 2.5]], dtype=float64)
>>> L.dot(U)[p]
DenseMatrix([[4., 7.],
             [2., 6.]], dtype=float64)
```

[`pc.qr`](../../docs/functions/pycauset.qr.md) gives `A = Q R`, with `Q` orthonormal:

```pycon
>>> Q, R = pc.qr(A)
>>> R
TriangularMatrix([[-4.47213595, -8.94427191],
                  [ 0.        ,  2.23606798]], dtype=float64)
>>> Q.dot(R)
DenseMatrix([[4., 7.],
             [2., 6.]], dtype=float64)
```

[`pc.cholesky`](../../docs/functions/pycauset.cholesky.md) factors a symmetric positive definite
matrix, made here with [`pc.symmetric`](../../docs/functions/pycauset.symmetric.md), as
`L L^T`:

```pycon
>>> S = pc.symmetric([ [4.0, 2.0], [2.0, 3.0] ])
>>> L = pc.cholesky(S)
>>> L
TriangularMatrix([[2.        , 0.        ],
                  [1.        , 1.41421356]], dtype=float64)
>>> L.dot(L.T)
SymmetricMatrix([[4., 2.],
                 [2., 3.]], dtype=float64)
```

[`pc.svd`](../../docs/functions/pycauset.svd.md) gives `A = U diag(s) Vh`, where `Vh` is the
conjugate transpose of `V`, and
[`pc.svdvals`](../../docs/functions/pycauset.svdvals.md) only the singular values `s`:

```pycon
>>> pc.svdvals(A)
DenseVector([10.19994217,  0.98039772], dtype=float64)
>>> U, s, Vh = pc.svd(A)
>>> U.dot(pc.diag(s)).dot(Vh)
DenseMatrix([[4., 7.],
             [2., 6.]], dtype=float64)
```

NumPy has no LU factorization; `pc.lu` matches `scipy.linalg.lu(A, p_indices=True)` (SciPy's default
returns the permutation as a dense matrix instead). Eigenvalues have a page of
their own: [[guides/howto/Eigenvalues|Get the eigenvalues of a matrix]].

## Why

In float64 and complex128 these match NumPy's results bit for bit, including the signs of `Q`, `R`
and the singular vectors (with NumPy built on the same OpenBLAS). In single precision the singular
vectors can differ from NumPy's by a sign. A square
triangular factor (`L` and `U` of `pc.lu`, `R` of `pc.qr`, `L` of `pc.cholesky`) is a
[[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]], which stores half the
numbers and keeps its class in later products; a rectangular one is dense.

## See also

- [[docs/functions/pycauset.inv.md|pycauset.inv]],
  [[docs/functions/pycauset.pinv.md|pycauset.pinv]],
  [[docs/functions/pycauset.det.md|pycauset.det]],
  [[docs/functions/pycauset.slogdet.md|pycauset.slogdet]]
- [[docs/functions/pycauset.lu.md|pycauset.lu]],
  [[docs/functions/pycauset.qr.md|pycauset.qr]],
  [[docs/functions/pycauset.cholesky.md|pycauset.cholesky]],
  [[docs/functions/pycauset.svd.md|pycauset.svd]]
- [[guides/howto/Solve a Linear System|Solve a linear system]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
