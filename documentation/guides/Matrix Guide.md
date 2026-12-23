# Matrix Guide

A covariance matrix is symmetric, a matrix of eigenvalues is diagonal, the factors of an LU
decomposition are triangular. PyCauset gives each of these shapes its own class, so a matrix
stores only the numbers it has, and an operation hands back a matrix of the right class. A
symmetric matrix stores one triangle; the sum of two symmetric matrices is symmetric, while
their product in general is not, and comes back dense:

```pycon
>>> import pycauset as pc
>>> A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
>>> A
DenseMatrix([[4., 1.],
             [2., 3.]], dtype=float64)
>>> S = pc.symmetric([ [2.0, 1.0], [1.0, 3.0] ])
>>> S + S
SymmetricMatrix([[4., 2.],
                 [2., 6.]], dtype=float64)
>>> S.dot(S)
SymmetricMatrix([[ 5.,  5.],
                 [ 5., 10.]], dtype=float64)
```

`A @ B` is the same product as `A.dot(B)`; this guide writes `A.dot(B)`.

## Making a matrix

### From data, or by shape

[`pc.matrix`](../docs/functions/pycauset.matrix.md) takes 2-D data (nested lists, a NumPy array,
another PyCauset matrix), as `np.array` does. [`pc.zeros`](../docs/functions/pycauset.zeros.md)
and [`pc.ones`](../docs/functions/pycauset.ones.md) take a shape, and `dtype` as a keyword
(`float64` by default, as in NumPy).

```pycon
>>> pc.matrix([ [1, 2], [3, 4] ])
DenseMatrix([[1, 2],
             [3, 4]], dtype=int32)
>>> pc.zeros((2, 3), dtype="float32")
DenseMatrix([[0., 0., 0.],
             [0., 0., 0.]], dtype=float32)
>>> pc.ones((3, 3), dtype=bool)
DenseMatrix([[1, 1, 1],
             [1, 1, 1],
             [1, 1, 1]], dtype=bool)
```

The `dtype` is the type of the elements; [dtypes](#dtypes) below lists them. A bool matrix
prints as 1 and 0.

[`pc.array`](../docs/functions/pycauset.array.md) follows the data's dimension: 1-D data gives a
vector, 2-D data a matrix.

```pycon
>>> pc.array([1, 2, 3])
DenseVector([1, 2, 3], dtype=int32)
>>> pc.array([ [1, 2, 3] ])
DenseMatrix([[1, 2, 3]], dtype=int32)
```

### With a structure

Each structure has its own constructor, which checks that the data has the structure:

| constructor | gives | checks |
|---|---|---|
| [`pc.symmetric(a)`](../docs/functions/pycauset.symmetric.md) | [`SymmetricMatrix`](../docs/classes/matrix/pycauset.SymmetricMatrix.md) | `a == a.T` |
| [`pc.antisymmetric(a)`](../docs/functions/pycauset.antisymmetric.md) | [`AntiSymmetricMatrix`](../docs/classes/matrix/pycauset.AntiSymmetricMatrix.md) | `a == -a.T` |
| [`pc.hermitian(a)`](../docs/functions/pycauset.hermitian.md) | [`HermitianMatrix`](../docs/classes/matrix/pycauset.HermitianMatrix.md) | `a == a.conj().T` |
| [`pc.diag(v)`](../docs/functions/pycauset.diag.md) | [`DiagonalMatrix`](../docs/classes/matrix/pycauset.DiagonalMatrix.md) | `v` is a vector of the diagonal |
| [`pc.identity(n)`](../docs/functions/pycauset.identity.md) | [`IdentityMatrix`](../docs/classes/matrix/pycauset.IdentityMatrix.md) | |
| [`pc.causal_matrix(a)`](../docs/functions/pycauset.causal_matrix.md) | [`TriangularMatrix`](../docs/classes/matrix/pycauset.TriangularMatrix.md) of `bool` | only 0 and 1, all above the diagonal |

```pycon
>>> pc.diag([1.0, 2.0, 3.0])
DiagonalMatrix([[1., 0., 0.],
                [0., 2., 0.],
                [0., 0., 3.]], dtype=float64)
>>> pc.identity(3)
IdentityMatrix([[1., 0., 0.],
                [0., 1., 0.],
                [0., 0., 1.]], dtype=float64)
>>> pc.hermitian([ [2.0, 1j], [-1j, 3.0] ])
HermitianMatrix([[2.+0.j, 0.+1.j],
                 [0.-1.j, 3.+0.j]], dtype=complex_float64)
```

Data that does not have the structure is refused:

```pycon
>>> pc.symmetric([ [1.0, 2.0], [3.0, 4.0] ])
Traceback (most recent call last):
  ...
ValueError: symmetric() input is not symmetric: A != A.T (within tolerance)
```

The structure comes from the constructor, never from the values: [`pc.matrix`](../docs/functions/pycauset.matrix.md) of a symmetric
array is a [`DenseMatrix`](../docs/classes/matrix/pycauset.DenseMatrix.md) all the same.

The last row of the table is for orders, such as the order of events in a causal set
([[guides/Causal Sets|Causal Sets]]): `C[i, j]` is 1 when item `i` comes before item `j`. It
is stored as bits, one per pair above the diagonal:

```pycon
>>> C = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
>>> C
TriangularMatrix([[0, 1, 1],
                  [0, 0, 1],
                  [0, 0, 0]], dtype=bool)
```

Triangles of other dtypes come from operations on triangles, shown in the next section.

## The structure classes

| class | stores | for example |
|---|---|---|
| `DenseMatrix` | every element, any shape | data with no structure |
| `TriangularMatrix` | the upper triangle | triangular factors, orders |
| `SymmetricMatrix` | one triangle | covariance and Gram matrices, `A + A.T` |
| `AntiSymmetricMatrix` | one triangle (the diagonal stored as zeros) | `A - A.T` |
| `HermitianMatrix` | one triangle (complex) | quantum-mechanical observables |
| [`SkewHermitianMatrix`](../docs/classes/matrix/pycauset.SkewHermitianMatrix.md) | one triangle (complex) | `1j` times a Hermitian matrix |
| `DiagonalMatrix` | the diagonal | scalings, eigenvalues |
| `IdentityMatrix` | one number, its scale | [`pc.identity(n)`](../docs/functions/pycauset.identity.md), `3 * I`, shifts `A - 3 * I` |

A triangle or a symmetric matrix takes half the memory of a dense one, a diagonal matrix `n`
numbers instead of `n * n`, and a dense or triangular `bool` matrix one bit per element. Some routines also get
cheaper: the determinant of a triangle is the product of its diagonal, and
[`pc.det`](../docs/functions/pycauset.det.md) reads only that.

## What an operation returns

An operation keeps a structure when its result is sure to have it, whatever the values, and
returns a dense matrix otherwise. The numbers and the dtype are the same as for dense
operands; only the class differs. For two operands of the same class:

| both operands | `A + B`, `A - B` | `A * B` (element-wise) | `A.dot(B)` |
|---|---|---|---|
| triangular | triangular | triangular | triangular |
| symmetric | symmetric | symmetric | dense (`S.dot(S)` of one matrix: symmetric) |
| antisymmetric | antisymmetric | symmetric | dense (`A.dot(A)` of one matrix: symmetric) |
| diagonal | diagonal | diagonal | diagonal |

With mixed classes the result keeps whatever structure is guaranteed:

- anything multiplied element-wise by a diagonal matrix is diagonal;
- anything multiplied element-wise by a triangle is a triangle;
- a diagonal matrix added to a triangle or a symmetric matrix keeps that class;
- a diagonal matrix times a triangle is a triangle;
- in a product, the identity leaves the other matrix's class unchanged;
- a scalar keeps the class (`2 * S` is symmetric; `1j * H` of a Hermitian `H` is
  skew-Hermitian), and `A + A.T` of one real matrix is symmetric (`A + A.H` Hermitian,
  `A - A.H` skew-Hermitian);
- a matrix times its own transpose, `A.dot(A.T)` or `A.T.dot(A)`, is symmetric (`A.dot(A.H)`
  Hermitian);
- an inverse keeps a symmetric, antisymmetric, Hermitian, skew-Hermitian, triangular or
  diagonal class, and a square factor of `pc.lu`, `pc.qr` or `pc.cholesky` is a triangle.

```pycon
>>> D = pc.diag([1.0, 2.0, 3.0])
>>> D.dot(C)
TriangularMatrix([[0., 1., 1.],
                  [0., 0., 2.],
                  [0., 0., 0.]], dtype=float64)
>>> A.T + A
SymmetricMatrix([[8., 3.],
                 [3., 6.]], dtype=float64)
>>> 3 * pc.identity(2)
IdentityMatrix([[3., 0.],
                [0., 3.]], dtype=float64)
```

Division is the exception: `A / B` is dense for most classes, because a structural zero
divided by zero is `nan` (a symmetric or diagonal matrix divided by one of the same class comes
back symmetric). [`pc.inv`](../docs/functions/pycauset.inv.md) and the factorisations keep the
classes listed above. Each class page lists its rules in full.

## dtypes

Most work uses `float64` (the default), `complex128`, an integer type or `bool`; a dense or
triangular `bool` matrix stores one bit per element. The smaller types (`int8` to `int64`, `uint8` to `uint64`,
`float16`, `float32`, `complex64`) save memory. `dtype=` takes a string, a NumPy dtype or a
Python type, and `A.dtype` is a string that compares equal to each of them:

```pycon
>>> import numpy as np
>>> pc.zeros(2, dtype=np.float32).dtype
'float32'
>>> A.dtype == np.float64
True
```

(Complex dtypes are named by their parts: `complex64` reads back as `'complex_float32'`.)

The dtype of a result follows NumPy's rules with three exceptions: integer results never wrap
around, Python integers become `int32`, and `float32` (or `complex_float32`) combined with a
double-precision type stays single precision (so that a large single-precision matrix does not
double in size by accident);
[[guides/Differences from NumPy|Differences from NumPy]] explains each.

## Transposes and slices

`A.T`, `A.H` (the conjugate transpose), a scaled matrix `2 * A` and a slice `A[0:2, 1:]` share
`A`'s memory, so they cost almost nothing to make, even for a matrix of many gigabytes. Each is
a matrix like any other. (A complex factor of a real matrix, `2j * A`, writes out a complex copy.)

Unlike NumPy's views, they do not share later changes with `A`: the first write to either one
gives it its own copy of the data. Writing into `A` does not change a transpose or slice taken
earlier, and writing into the slice does not change `A`:

```pycon
>>> M = pc.matrix([ [1.0, 2.0, 3.0], [4.0, 5.0, 6.0] ])
>>> W = M[:, 1:]
>>> W[0, 0] = 20.0
>>> M[0, 1]
2.0
>>> Mt = M.T
>>> M[0, 1] = -2.0
>>> Mt[1, 0]
2.0
```

So a result never changes behind your back, and there is no need for `.copy()` to protect one.

A slice of a structured matrix keeps the class when it is a square window on the diagonal (a
window of a triangle is a triangle), and is dense otherwise:

```pycon
>>> C[1:3, 1:3]
TriangularMatrix([[0, 1],
                  [0, 0]], dtype=bool)
>>> C[0:2, 1:3]
DenseMatrix([[1, 1],
             [0, 1]], dtype=bool)
```

## Indexing and assignment

PyCauset implements NumPy's indexing for every class (a `BlockMatrix` takes no paired index
arrays). A key that is not a tuple indexes rows (`M[0]` is row 0, `M[1:]`, `M[ [0, 2] ]`), and
iterating a matrix gives its rows. `M[0]` is a new vector, so `M[0][0] = x` changes that vector,
not `M`, and raises nothing: write `M[0, 0] = x` (one key) to change `M`.

* **Basic keys**: integers (negative from the end), slices with any step, `...`. An integer drops
  its axis: `M[0, :]` is a vector.
* **Index arrays and masks**: 1-D integer arrays and 1-D boolean masks per axis, as in NumPy; two
  1-D index arrays pick elements pairwise (`M[rows, cols]`). A 2-D boolean mask of the matrix's
  shape (`M[M > 5]`) gives the selected elements as a vector, in row-major order.
* `M[np.ix_(r, c)]` is the grid of rows `r` and columns `c`, as in NumPy (the same values as
  `M[r][:, c]`, and it can be assigned). With the same positions for rows and columns it is a
  principal submatrix, which keeps a symmetric, antisymmetric, Hermitian or skew-Hermitian class
  (the restriction of `pc.pauli_jordan(c)` to a region, `iD[np.ix_(idx, idx)]`, is not written out
  dense), and a triangular or diagonal class when the positions increase. Other index arrays of
  two or more dimensions raise `IndexError`. `None` / `np.newaxis` raise `IndexError` too:
  matrices stay 2-D.

```pycon
>>> M = pc.matrix([ [1.0, 2.0, 3.0], [4.0, 5.0, 6.0] ])
>>> M[1]
DenseVector([4., 5., 6.], dtype=float64)
>>> M[:, ::-1]
DenseMatrix([[3., 2., 1.],
             [6., 5., 4.]], dtype=float64)
>>> M[np.array([0, 1]), np.array([2, 1])]
DenseVector([3., 5.], dtype=float64)
>>> M[M > 2.5]
DenseVector([3., 4., 5., 6.], dtype=float64)
```

Assignment takes a scalar, a list, a NumPy array or a PyCauset object on the right, with NumPy's
broadcasting; a shape mismatch raises `ValueError` and writes nothing.

```pycon
>>> M[:, 0] = [10.0, 40.0]
>>> M[M > 5] = 0.0
>>> M
DenseMatrix([[0., 2., 3.],
             [0., 5., 0.]], dtype=float64)
```

A value that does not fit raises: writing 300 into an `int8` matrix raises `OverflowError`, a
Python complex into a real matrix `TypeError`, and a non-zero value outside the stored part of
a structured matrix `ValueError`. A block written into a symmetric, antisymmetric, Hermitian or
skew-Hermitian matrix that sets both `(i, j)` and `(j, i)` must give them mirrored values
(`S[:, :] = [[1, 2], [3, 4]]` raises `ValueError` and writes nothing, as `pc.symmetric` of that data
does). A NumPy array is converted with NumPy's own casting rules (as `astype` does), with a
[`PyCausetDTypeWarning`](../docs/classes/core/pycauset.PyCausetWarning.md) when the cast
narrows ([[guides/Value Bounds|Value Bounds]]).

## Comparisons

`== != < <= > >=` are element-wise and give a bool matrix, against a matrix, a NumPy array or a
scalar.

```pycon
>>> E = pc.matrix([ [1, 2], [3, 4] ])
>>> E > 2
DenseMatrix([[0, 0],
             [1, 1]], dtype=bool)
>>> pc.sum(E > 2)
2
```

Comparisons follow NumPy. As with NumPy arrays, `bool(M)` of more than one element raises
`ValueError`, so `if A == B:` cannot pass silently; test whole matrices with
[`pc.sum`](../docs/functions/pycauset.sum.md):

```pycon
>>> pc.sum(E == E) == E.size
True
```

## Block matrices

A [`BlockMatrix`](../docs/classes/matrix/pycauset.BlockMatrix.md) is a large matrix held as a
grid of smaller ones, each of which keeps its own class: a matrix whose off-diagonal blocks
are identities stores those blocks as one number each.
[`pc.matrix`](../docs/functions/pycauset.matrix.md) of a grid of matrices makes one:

```pycon
>>> P = pc.matrix([ [2.0, 3.0], [4.0, 5.0] ])
>>> BM = pc.matrix([ [pc.identity(2), P], [P, pc.identity(2)] ])
>>> BM.shape
(4, 4)
>>> BM[0, 2]
2.0
```

A block matrix is a matrix like any other: every function takes it. Element-wise operations
and products give block matrices, computed block by block, so the identity blocks above stay
identities; the rest (`pc.det(BM)`, `pc.inv(BM)`, `pc.sum(BM)`, ...) read it as the matrix it
is. `BM.get_block(r, c)` and `BM.set_block(r, c, block)` read and replace one block, and
`pc.save` writes the blocks as they are, in one file.

## Where a matrix lives

Small matrices live in memory. A matrix larger than a limit you can set is kept in a file on
disk instead, and behaves the same, only slower; `A.backing_file` says which, `":memory:"` or
the file's path. [[guides/Storage and Memory|Storage and Memory]] explains the limit, and
[[guides/Saving and Loading Data|Saving and Loading Data]] how to save a matrix yourself.

## See also

- [[guides/Vector Guide|Vector Guide]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
- [[guides/NxM Support|Rectangular matrices]]
- [[guides/Value Bounds|Value Bounds]]: how integer results are sized
- [[guides/Differences from NumPy|Differences from NumPy]]
- [[guides/Lazy Evaluation|Lazy Evaluation]]
- [[docs/classes/matrix/index.md|Matrix classes]]
