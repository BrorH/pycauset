# Solve a linear system

Find `x` with `A.dot(x) == b`: for one right-hand side or many, for a triangular matrix, and in
the least-squares sense when there are more equations than unknowns.

## A square system

Build a matrix with [`pc.matrix`](../../docs/functions/pycauset.matrix.md) and a vector with
[`pc.vector`](../../docs/functions/pycauset.vector.md). [`pc.solve`](../../docs/functions/pycauset.solve.md)
takes the matrix and the right-hand side:

```pycon
>>> import pycauset as pc
>>> A = pc.matrix([ [4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0] ])
>>> b = pc.vector([1.0, 2.0, 3.0])
>>> x = pc.solve(A, b)
>>> x
DenseVector([0.22222222, 0.11111111, 1.44444444], dtype=float64)
>>> A.dot(x)
DenseVector([1., 2., 3.], dtype=float64)
```

(`A @ x` is the same product as `A.dot(x)`.) Several right-hand sides are the columns of a
matrix, and the answer has one column for each:

```pycon
>>> B = pc.matrix([ [1.0, 0.0], [0.0, 1.0], [1.0, 1.0] ])
>>> pc.solve(A, B)
DenseMatrix([[ 0.33333333, -0.05555556],
             [-0.33333333,  0.22222222],
             [ 0.66666667,  0.38888889]], dtype=float64)
```

A singular matrix has no solution, and `pc.solve` raises `numpy.linalg.LinAlgError`, the same
exception NumPy raises:

```pycon
>>> pc.solve(pc.matrix([ [1.0, 2.0], [2.0, 4.0] ]), pc.vector([1.0, 1.0]))
Traceback (most recent call last):
    ...
numpy.linalg.LinAlgError: Singular matrix (zero pivot at 2)
```

## A triangular or diagonal system

When `A` is a [`TriangularMatrix`](../../docs/classes/matrix/pycauset.TriangularMatrix.md) or a
[`DiagonalMatrix`](../../docs/classes/matrix/pycauset.DiagonalMatrix.md),
[`pc.solve`](../../docs/functions/pycauset.solve.md) does one triangular solve, O(n^2) instead
of the O(n^3) of a general solve. PyCauset picks the solve from the class of `A`.
[`pc.diag`](../../docs/functions/pycauset.diag.md) builds a diagonal matrix in one line;
[[guides/howto/Build a Structured Matrix|Build a matrix with a structure]] shows the triangular
one.

```pycon
>>> pc.solve(pc.diag([2.0, 4.0, 8.0]), b)
DenseVector([0.5  , 0.5  , 0.375], dtype=float64)
```

[`pc.solve_triangular`](../../docs/functions/pycauset.solve_triangular.md) gives the same
answer and refuses any other class, a NumPy array or a `DenseMatrix` holding a triangle included
(wrap it with [`pc.triu`](../../docs/functions/pycauset.triu.md)), which makes it an assertion as well.

## More equations than unknowns

[`pc.lstsq`](../../docs/functions/pycauset.lstsq.md) gives the `x` that makes `M.dot(x)`
closest to `y`:

```pycon
>>> M = pc.matrix([ [1.0, 0.0], [1.0, 1.0], [1.0, 2.0] ])
>>> y = pc.vector([1.0, 2.0, 2.0])
>>> pc.lstsq(M, y)
DenseVector([1.16666667, 0.5       ], dtype=float64)
```

It returns only `x`, where NumPy's `lstsq` returns a tuple (x, residuals, rank, singular
values). The rank is [`pc.matrix_rank(M)`](../../docs/functions/pycauset.matrix_rank.md) and the
singular values [`pc.svdvals(M)`](../../docs/functions/pycauset.svdvals.md).

## Why

Prefer `pc.solve(A, b)` to `pc.inv(A).dot(b)`: it is cheaper and more accurate. Integer input
is solved in `float64`, as in NumPy ([[guides/howto/Choose a dtype|Choose a dtype]]).

## See also

- [[docs/functions/pycauset.solve.md|pycauset.solve]],
  [[docs/functions/pycauset.solve_triangular.md|pycauset.solve_triangular]],
  [[docs/functions/pycauset.lstsq.md|pycauset.lstsq]]
- [[docs/functions/pycauset.inv.md|pycauset.inv]],
  [[docs/functions/pycauset.pinv.md|pycauset.pinv]]
- [[guides/howto/Invert or Factor a Matrix|Invert or factor a matrix]]
- [[guides/howto/Build a Structured Matrix|Build a matrix with a structure]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
