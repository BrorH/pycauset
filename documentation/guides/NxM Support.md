# Rectangular matrices

A dense matrix can have any shape `(rows, cols)`, in every dtype. A tall matrix, with more
rows than columns, is what a least-squares fit uses:

```pycon
>>> import pycauset as pc
>>> A = pc.matrix([ [1.0, 2.0], [3.0, 4.0], [5.0, 6.0] ])
>>> A.shape
(3, 2)
>>> A.T
DenseMatrix([[1., 3., 5.],
             [2., 4., 6.]], dtype=float64)
>>> A.T.dot(A)
SymmetricMatrix([[35., 44.],
                 [44., 56.]], dtype=float64)
```

[`A.T`](../docs/classes/matrix/pycauset.MatrixBase.md) is cheap: it reads `A`'s data without
copying it, and a later write into `A` does not change an `A.T` taken earlier. `A.T @ A` is the
same product as `A.T.dot(A)`.

This page lists what works with a rectangular matrix and what needs a square one. The
structured matrices (triangular, symmetric, diagonal, see the
[[guides/Matrix Guide|Matrix Guide]]) are square.

## Making one and multiplying

[`pc.zeros`](../docs/functions/pycauset.zeros.md), [`pc.ones`](../docs/functions/pycauset.ones.md)
and [`pc.empty`](../docs/functions/pycauset.empty.md) take a shape `(rows, cols)`, and
[`pc.matrix`](../docs/functions/pycauset.matrix.md) takes 2-D data of any shape. Products follow
NumPy: `(m, k)` times `(k, n)` gives `(m, n)`, and a vector goes on either side.
[`pc.identity`](../docs/functions/pycauset.identity.md) is the one structured matrix that can be
rectangular, with ones on the diagonal up to `min(rows, cols)`:

```pycon
>>> pc.identity((2, 3))
IdentityMatrix([[1., 0., 0.],
                [0., 1., 0.]], dtype=float64)
```

## Element-wise arithmetic

Arithmetic and comparisons broadcast as in NumPy. A 1-D vector is taken as a row and added to
every row, and a one-column matrix to every column; two shapes that do not fit raise
`ValueError`:

```pycon
>>> A + pc.vector([10.0, 20.0])
DenseMatrix([[11., 22.],
             [13., 24.],
             [15., 26.]], dtype=float64)
>>> A + pc.matrix([ [1.0], [2.0], [3.0] ])
DenseMatrix([[2., 3.],
             [5., 6.],
             [8., 9.]], dtype=float64)
>>> A + pc.ones((2, 2))
Traceback (most recent call last):
    ...
ValueError: add: operands could not be broadcast together with shapes (3,2) and (2,2)
```

## Least squares and decompositions

[`pc.lstsq`](../docs/functions/pycauset.lstsq.md) finds the `x` that makes `A.dot(x)` closest
to `b`. Here `b` is built from `x = [1, 2]`, so the fit is exact and `lstsq` recovers it:

```pycon
>>> b = A.dot(pc.vector([1.0, 2.0]))
>>> b
DenseVector([ 5., 11., 17.], dtype=float64)
>>> pc.lstsq(A, b)
DenseVector([1., 2.], dtype=float64)
>>> pc.matrix_rank(A)
2
```

[`pc.matrix_rank`](../docs/functions/pycauset.matrix_rank.md) says the two columns are
independent, which is why the fit has one answer. The decompositions take any shape too:

```pycon
>>> U, s, Vh = pc.svd(A)
>>> U.shape, s.shape, Vh.shape
((3, 3), (2,), (2, 2))
>>> Q, R = pc.qr(A)
>>> Q.shape, R.shape
((3, 2), (2, 2))
```

In [`pc.svd`](../docs/functions/pycauset.svd.md) `U` is 3 x 3, so its last column is a unit
vector orthogonal to the columns of `A`; in [`pc.qr`](../docs/functions/pycauset.qr.md) `Q` is
3 x 2, with `Q.dot(R)` equal to `A`. `lstsq` returns the solution only, without NumPy's
residuals, rank and singular values ([[guides/Differences from NumPy|Differences from NumPy]]).

The same holds for [`pc.svdvals`](../docs/functions/pycauset.svdvals.md),
[`pc.lu`](../docs/functions/pycauset.lu.md), [`pc.pinv`](../docs/functions/pycauset.pinv.md),
[`pc.norm`](../docs/functions/pycauset.norm.md),
[`pc.cond`](../docs/functions/pycauset.cond.md) and
[`pc.trace`](../docs/functions/pycauset.trace.md)
([[guides/Linear Algebra Operations|Linear Algebra Operations]]). `np.asarray(A)` has `A`'s
shape, and [`pc.save`](../docs/functions/pycauset.save.md) and
[`pc.load`](../docs/functions/pycauset.load.md) keep the shape and the transpose.

## What needs a square matrix

These raise `numpy.linalg.LinAlgError` for a rectangular matrix, as NumPy does:

* [`pc.det`](../docs/functions/pycauset.det.md),
  [`pc.slogdet`](../docs/functions/pycauset.slogdet.md),
  [`pc.inv`](../docs/functions/pycauset.inv.md),
  [`pc.matrix_power`](../docs/functions/pycauset.matrix_power.md) and
  [`pc.cholesky`](../docs/functions/pycauset.cholesky.md);
* [`pc.solve`](../docs/functions/pycauset.solve.md), for its coefficient matrix (the
  right-hand side need not be square);
* the eigenvalue functions [`pc.eig`](../docs/functions/pycauset.eig.md),
  [`pc.eigvals`](../docs/functions/pycauset.eigvals.md),
  [`pc.eigh`](../docs/functions/pycauset.eigh.md) and
  [`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md), with or without the number of
  eigenvalues `k`.

```pycon
>>> pc.det(A)
Traceback (most recent call last):
    ...
numpy.linalg.LinAlgError: Last 2 dimensions of the array must be square
```

The structured classes take one size `n` in their constructors, never two. A causal matrix is
triangular, so it is square too.

## See also

- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
