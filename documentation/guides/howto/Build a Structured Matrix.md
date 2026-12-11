# Build a matrix with a structure

Make a symmetric, antisymmetric, Hermitian, triangular, diagonal or identity matrix, so that
PyCauset stores only what the structure needs and uses the algorithms made for it.

In PyCauset the structure is the class of the matrix. You choose it when you build the matrix:
[`pc.matrix`](../../docs/functions/pycauset.matrix.md) always gives a
[`DenseMatrix`](../../docs/classes/matrix/pycauset.DenseMatrix.md), even when the values happen
to be symmetric, because PyCauset never guesses a structure from the values.

```pycon
>>> import pycauset as pc
>>> pc.matrix([ [1.0, 2.0], [2.0, 1.0] ])
DenseMatrix([[1., 2.],
             [2., 1.]], dtype=float64)
```

## The constructors

Each structure has a function that takes the values (a nested list or a NumPy array) and checks
them once:

```pycon
>>> pc.symmetric([ [2.0, 1.0], [1.0, 3.0] ])
SymmetricMatrix([[2., 1.],
                 [1., 3.]], dtype=float64)
>>> pc.antisymmetric([ [0.0, 1.0], [-1.0, 0.0] ])
AntiSymmetricMatrix([[ 0.,  1.],
                     [-1.,  0.]], dtype=float64)
>>> pc.hermitian([ [2.0, 1j], [-1j, 3.0] ])
HermitianMatrix([[2.+0.j, 0.+1.j],
                 [0.-1.j, 3.+0.j]], dtype=complex_float64)
>>> pc.diag([1.0, 2.0, 3.0])
DiagonalMatrix([[1., 0., 0.],
                [0., 2., 0.],
                [0., 0., 3.]], dtype=float64)
>>> pc.identity(3)
IdentityMatrix([[1., 0., 0.],
                [0., 1., 0.],
                [0., 0., 1.]], dtype=float64)
>>> pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
TriangularMatrix([[0, 1, 1],
                  [0, 0, 1],
                  [0, 0, 0]], dtype=bool)
```

| function | class | stores |
|---|---|---|
| [`pc.symmetric`](../../docs/functions/pycauset.symmetric.md) | [`SymmetricMatrix`](../../docs/classes/matrix/pycauset.SymmetricMatrix.md) | one triangle, n(n+1)/2 values |
| [`pc.antisymmetric`](../../docs/functions/pycauset.antisymmetric.md) | [`AntiSymmetricMatrix`](../../docs/classes/matrix/pycauset.AntiSymmetricMatrix.md) | the strict upper triangle (the diagonal is zero) |
| [`pc.hermitian`](../../docs/functions/pycauset.hermitian.md) | [`HermitianMatrix`](../../docs/classes/matrix/pycauset.HermitianMatrix.md) | one triangle (`H` equals `H.conj().T`) |
| [`pc.diag`](../../docs/functions/pycauset.diag.md) | [`DiagonalMatrix`](../../docs/classes/matrix/pycauset.DiagonalMatrix.md) | n values |
| [`pc.identity`](../../docs/functions/pycauset.identity.md) | [`IdentityMatrix`](../../docs/classes/matrix/pycauset.IdentityMatrix.md) | a size, no values; `pc.identity(3) * 5.0` is still an identity matrix |
| [`pc.causal_matrix`](../../docs/functions/pycauset.causal_matrix.md) | [`TriangularMatrix`](../../docs/classes/matrix/pycauset.TriangularMatrix.md) of `bool` | one bit per pair above the diagonal |

Values that do not have the structure are refused. Floats are compared with a tolerance, as
NumPy's `isclose` does, so rounding noise passes; `rtol=` and `atol=` change it.

```pycon
>>> pc.symmetric([ [1.0, 2.0], [2.1, 1.0] ])
Traceback (most recent call last):
    ...
ValueError: symmetric() input is not symmetric: A != A.T (within tolerance)
```

## A triangular matrix

A [`TriangularMatrix`](../../docs/classes/matrix/pycauset.TriangularMatrix.md) holds an upper
triangle, with or without its diagonal (`has_diagonal=True` keeps it, `False` stores only the
entries above it). Make one of the size you need, then fill it from a nested list, a NumPy
array or element by element:

```pycon
>>> T = pc.TriangularMatrix(3, has_diagonal=True)
>>> T[:, :] = [ [1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0] ]
>>> T[0, 1] = 2.0
>>> T[0, 1]
2.0
```

Only the upper triangle exists, so assigning below the diagonal, as in `T[2, 0] = 1.0`, raises a
`ValueError`.

A lower triangle is the transpose of an upper one. `T.T` is a new matrix with the same values;
take it again after you change `T`:

```pycon
>>> T.T
TriangularMatrix([[1., 0., 0.],
                  [2., 4., 0.],
                  [3., 5., 6.]], dtype=float64)
```

## What operations keep

An operation keeps a structure when its result is sure to have it, whatever the values. A sum
of two symmetric matrices is symmetric, and so is `M + M.T` for any square `M`:

```pycon
>>> S = pc.symmetric([ [2.0, 1.0], [1.0, 3.0] ])
>>> S + S
SymmetricMatrix([[4., 2.],
                 [2., 6.]], dtype=float64)
>>> M = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> M + M.T
SymmetricMatrix([[2., 5.],
                 [5., 8.]], dtype=float64)
```

A product of two symmetric matrices is in general not symmetric, so it is dense (`S.dot(R)` is
the same product as `S @ R`):

```pycon
>>> R = pc.symmetric([ [0.0, 1.0], [1.0, 0.0] ])
>>> S.dot(R)
DenseMatrix([[1., 2.],
             [3., 1.]], dtype=float64)
```

Products and sums of upper triangular matrices stay upper triangular, and so do those of
diagonal matrices:

```pycon
>>> T.dot(T)
TriangularMatrix([[ 1., 10., 31.],
                  [ 0., 16., 50.],
                  [ 0.,  0., 36.]], dtype=float64)
>>> D = pc.diag([1.0, 2.0, 3.0])
>>> D.dot(D)
DiagonalMatrix([[1., 0., 0.],
                [0., 4., 0.],
                [0., 0., 9.]], dtype=float64)
```

For a causal matrix `C`, entry `(i, k)` of `C.dot(C)` is the number of elements `j` with
`i < j < k`: the paths of length two from `i` to `k`. The product stays upper triangular, in
the smallest integer type that holds the largest possible count
([[guides/howto/Choose a dtype|Choose a dtype]]):

```pycon
>>> C = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
>>> C.dot(C)
TriangularMatrix([[0, 0, 1],
                  [0, 0, 0],
                  [0, 0, 0]], dtype=int8)
```

The [[guides/Matrix Guide|Matrix Guide]] has the result class of every pair of operands.

## Why

A structure class stores only what the structure needs, and the algorithms follow the class.
The figure shows the bytes each class takes for a matrix of order 2048, a causal matrix
needing far fewer than a dense `float64` one. [`pc.solve`](../../docs/functions/pycauset.solve.md) with a
triangular matrix is a single triangular solve, and
[`pc.inv`](../../docs/functions/pycauset.inv.md) of a diagonal matrix is n divisions.

![Bytes per structure class at n = 2048](../../docs/assets/figures/structure_memory.png)

## See also

- [[docs/functions/pycauset.symmetric.md|pycauset.symmetric]],
  [[docs/functions/pycauset.antisymmetric.md|pycauset.antisymmetric]],
  [[docs/functions/pycauset.hermitian.md|pycauset.hermitian]]
- [[docs/functions/pycauset.diag.md|pycauset.diag]],
  [[docs/functions/pycauset.identity.md|pycauset.identity]],
  [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]
- [[docs/classes/matrix/pycauset.TriangularMatrix.md|pycauset.TriangularMatrix]],
  [[docs/classes/matrix/pycauset.SymmetricMatrix.md|pycauset.SymmetricMatrix]]
- [[guides/howto/Choose a dtype|Choose a dtype]]
- [[guides/Matrix Guide|Matrix Guide]]
