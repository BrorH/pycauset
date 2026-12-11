# Matrix Guide

A causal matrix, a covariance matrix and a diagonal matrix of eigenvalues are all matrices, but
they do not need the same storage. PyCauset gives each kind its own class, so that a matrix
stores only what it has and an operation hands back the right kind of object. A symmetric
matrix stores one triangle, so a sum of two keeps its class and a product, which is in general
not symmetric, does not:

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
DenseMatrix([[ 5.,  5.],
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

Each structure has a constructor that checks its input:

| constructor | gives | checks |
|---|---|---|
| [`pc.symmetric(a)`](../docs/functions/pycauset.symmetric.md) | [`SymmetricMatrix`](../docs/classes/matrix/pycauset.SymmetricMatrix.md) | `a == a.T` |
| [`pc.antisymmetric(a)`](../docs/functions/pycauset.antisymmetric.md) | [`AntiSymmetricMatrix`](../docs/classes/matrix/pycauset.AntiSymmetricMatrix.md) | `a == -a.T`, zero diagonal |
| [`pc.hermitian(a)`](../docs/functions/pycauset.hermitian.md) | [`HermitianMatrix`](../docs/classes/matrix/pycauset.HermitianMatrix.md) | `a == a.conj().T`, so a complex matrix |
| [`pc.diag(v)`](../docs/functions/pycauset.diag.md) | [`DiagonalMatrix`](../docs/classes/matrix/pycauset.DiagonalMatrix.md) | 1-D input |
| [`pc.identity(n)`](../docs/functions/pycauset.identity.md) | [`IdentityMatrix`](../docs/classes/matrix/pycauset.IdentityMatrix.md) | nothing |
| [`pc.causal_matrix(data)`](../docs/functions/pycauset.causal_matrix.md) | [`TriangularMatrix`](../docs/classes/matrix/pycauset.TriangularMatrix.md) of `bool` | 0 / 1 values above the diagonal |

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

The causal matrix of a causal set is a bool `TriangularMatrix`: an upper triangle, stored as
one bit per pair. Sprinkle 5 events into a region of Minkowski space with
[`pc.causet`](../docs/functions/pycauset.causet.md) ([[guides/Causal Sets|Causal Sets]]) and
read its causal matrix `C` (the attribute [`.C`](../docs/classes/spacetime/pycauset.CausalSet.md)).
`C[i, j] = 1` means event `i` precedes event `j`:

```pycon
>>> C = pc.causet(5, seed=1).C
>>> C
TriangularMatrix([[0, 0, 1, 1, 1],
                  [0, 0, 1, 0, 1],
                  [0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0]], dtype=bool)
```

A matrix has the structure of the constructor you used. A dense matrix with zeros below the
diagonal is still dense, and a structured matrix refuses what its structure cannot hold:

```pycon
>>> pc.matrix([ [1.0, 2.0], [0.0, 3.0] ])
DenseMatrix([[1., 2.],
             [0., 3.]], dtype=float64)
>>> pc.symmetric([ [1.0, 2.0], [3.0, 4.0] ])
Traceback (most recent call last):
  ...
ValueError: symmetric() input is not symmetric: A != A.T (within tolerance)
```

## The structure classes

Each class takes any element type that makes sense for its structure (the
[class index](../docs/classes/matrix/index.md) lists them).

| class | stores | typical use |
|---|---|---|
| `DenseMatrix` | every element, any `rows x cols` | general data, results with no structure |
| `TriangularMatrix` | the upper triangle, with or without the diagonal | causal matrices (bool), retarded propagators |
| `SymmetricMatrix` | the upper triangle, `A == A.T` | covariance, Gram matrices, `A + A.T` |
| `AntiSymmetricMatrix` | the strict upper triangle, `A == -A.T` | `C - C.T`, the Pauli-Jordan function |
| `HermitianMatrix` | the upper triangle, `A == A.conj().T` (complex) | quantum operators, `i (C - C.T)` |
| [`SkewHermitianMatrix`](../docs/classes/matrix/pycauset.SkewHermitianMatrix.md) | the upper triangle, `A == -A.conj().T` (complex) | generators of unitary evolution |
| `DiagonalMatrix` | the diagonal | scalings, eigenvalue matrices |
| `IdentityMatrix` | nothing (a factor at most) | `I`, `c * I`, shifts `A - c * I` |

A triangle or a symmetric matrix takes half the memory of a dense one, a diagonal matrix `n`
numbers instead of `n^2`, and a causal matrix one bit per pair
([[guides/Storage and Memory|Storage and Memory]]).

### Choosing a class

Ask in this order and take the first yes:

1. A relation, 0 or 1 above the diagonal: `pc.causal_matrix`.
2. Only a diagonal, all entries equal: `pc.identity(n)` times a factor.
3. Only a diagonal: `pc.diag(v)`.
4. Zero below the diagonal: a `TriangularMatrix`.
5. `A == A.T` or `A == -A.T`: `pc.symmetric` or `pc.antisymmetric`.
6. Complex, with `A == A.conj().T`: `pc.hermitian`.
7. Otherwise `pc.matrix`.

A triangle also makes the routines that use it cheaper: the determinant of a triangle is the
product of its diagonal, so [`pc.det`](../docs/functions/pycauset.det.md) reads the diagonal.

```pycon
>>> F = C.astype("float64") + pc.identity(5)
>>> pc.det(F)
1.0
```

## What an operation returns

An operation keeps the structure its result has by construction, and is dense otherwise.
Symmetric plus symmetric is symmetric; symmetric times symmetric is in general not, so it is
dense (the product of `S` above is the example). Some more:

```pycon
>>> D = pc.diag([1.0, 2.0, 3.0, 4.0, 5.0])
>>> D.dot(F)
TriangularMatrix([[1., 0., 1., 1., 1.],
                  [0., 2., 2., 0., 2.],
                  [0., 0., 3., 0., 3.],
                  [0., 0., 0., 4., 0.],
                  [0., 0., 0., 0., 5.]], dtype=float64)
>>> 3 * pc.identity(2)
IdentityMatrix([[3., 0.],
                [0., 3.]], dtype=float64)
>>> A.T + A
SymmetricMatrix([[8., 3.],
                 [3., 6.]], dtype=float64)
```

The product of a causal matrix with itself counts the events between each related pair. It
stays a triangle, in the smallest integer type that holds the counts, and comparing it with 0
gives the causal matrix of the pairs joined by a chain of two links:

```pycon
>>> C.dot(C)
TriangularMatrix([[0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0]], dtype=int8)
>>> C.dot(C) > 0
TriangularMatrix([[0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 1],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0]], dtype=bool)
```

The result class for every pair of operand classes is in
[[guides/Structured Operation Tables|Structured Operation Tables]]; each class page lists its
element-wise rules. A few rules the tables do not show:

* For float matrices, `A + A.T` of one matrix is a `SymmetricMatrix` and `A - A.T` an
  `AntiSymmetricMatrix`.
* `/` of a triangle or a diagonal matrix is dense: 0 / 0 is `nan`, so the empty part is not
  zero.
* A scalar keeps the class: `2 * S` is symmetric, `3 * I` an identity with the factor 3.
* [`pc.inv`](../docs/functions/pycauset.inv.md) and the factorizations return dense matrices.

Values and dtypes do not depend on the class: `S.dot(S)` has the values and dtype of the same
product of two dense matrices. One difference from NumPy: the empty part of a structured matrix
(below the diagonal of a triangle, off the diagonal of a diagonal matrix) is a zero that stays
zero against `inf`, where NumPy's `0 * inf` is `nan`
([[guides/Differences from NumPy|Differences from NumPy]]):

```pycon
>>> import numpy as np
>>> pc.diag([1.0, 2.0]) * pc.matrix([ [np.inf, np.inf], [np.inf, np.inf] ])
DiagonalMatrix([[inf,  0.],
                [ 0., inf]], dtype=float64)
```

## dtypes

The `dtype` of a matrix is the type of its elements. The ones you will pick are `float64` (the
default), `complex128`, an integer type (`int32` for Python integers, `int64` for NumPy ones)
and `bool`, which stores one bit per element in a dense matrix or a triangle. PyCauset also has
`int8` to `int64`, `uint8` to `uint64`, `float16`, `float32` and `complex64`
(`complex_float32`) and `complex_float16`; [[internals/DType System|DType System]] has the
full list and how operations compute in each.

`dtype=` takes a string, a NumPy dtype, a Python type, or the module's tokens (`pc.float32`).
`A.dtype` is PyCauset's name for it, a string that compares equal to every spelling:

```pycon
>>> pc.zeros(2, dtype=np.float32).dtype
'float32'
>>> pc.zeros(2, dtype="complex64").dtype
'complex_float32'
>>> A.dtype == np.float64
True
```

**Defaults.** Data without a dtype of its own gets the one NumPy would give it, with one
change: Python integers are `int32`, not `int64`, which halves the memory. A NumPy array keeps
its dtype.

```pycon
>>> pc.matrix([ [1, 2] ]).dtype
'int32'
>>> pc.matrix(np.array([ [1, 2] ])).dtype
'int64'
```

**Combining dtypes** follows NumPy's rules, with two differences:

* Integer arithmetic never wraps: the result widens when its values need it
  ([[guides/Value Bounds|Value Bounds]]).
* `float32` with `float64` gives `float32`, where NumPy gives `float64`, and a
  [`PyCausetDTypeWarning`](../docs/classes/core/pycauset.PyCausetWarning.md) says so. Convert
  the narrower operand first to compute in the wider type.

```pycon
>>> k = pc.matrix(np.array([ [100, 1] ], dtype=np.int8))
>>> k + k
DenseMatrix([[200,   2]], dtype=int16)
```

The complete list is in [[guides/Differences from NumPy|Differences from NumPy]].

## Views: transposes, factors and slices

`A.T` does not copy the data: it is a **view**, an object that reads the same numbers in
another order. A view takes no extra memory, and behaves as an ordinary matrix of its class and
dtype. These return views:

| expression | what is shared |
|---|---|
| `A.T`, `A.transpose()` | the elements, read transposed |
| `A.conj()`, `A.H` | the elements, conjugated and transposed |
| `k * A`, `A * k`, `-A` | the elements, with a factor |
| `A[i:j, k:l]` of a dense matrix (step 1) | a window of the elements |

A view that computes its elements when they are read (a transpose, a factor) has
[`is_lazy`](../docs/classes/matrix/pycauset.MatrixBase.md) `True` ([[guides/Lazy Evaluation|Lazy
Evaluation]]); a dense window is read in place, so its `is_lazy` is False.

```pycon
>>> M = pc.matrix([ [1.0, 2.0, 3.0], [4.0, 5.0, 6.0] ])
>>> M.T
DenseMatrix([[1., 4.],
             [2., 5.],
             [3., 6.]], dtype=float64)
>>> 2.5 * M
DenseMatrix([[ 2.5,  5. ,  7.5],
             [10. , 12.5, 15. ]], dtype=float64)
>>> M[:, 1:].is_lazy
False
```

### Writing into a view

Writing into a slice or a transpose never changes the original, and writing into the original
never changes a view taken earlier. (NumPy differs: its basic slices and `.T` share writes.)

```pycon
>>> W = M[:, 1:]
>>> W[0, 0] = 20.0
>>> M[0, 1]
2.0
>>> Mt = M.T
>>> M[1, 2] = -6.0
>>> Mt[2, 1]
6.0
```

### When a copy happens

Everything that is not in the view table is a new matrix with its own storage:

* a slice with a step other than 1 (`M[::2, :]`), an index array or a mask;
* a slice of a structured matrix. A window with the same rows and columns keeps the class (a
  window of a triangle is a triangle, of a causal matrix the causal matrix of the sub-causet);
  other windows are dense;
* `M.copy()` and `M.astype(dtype)`.

```pycon
>>> F[1:4, 1:4]
TriangularMatrix([[1., 1., 0.],
                  [0., 1., 0.],
                  [0., 0., 1.]], dtype=float64)
>>> F[0:2, 1:3]
DenseMatrix([[0., 1.],
             [1., 1.]], dtype=float64)
>>> C[2:5, 2:5]
TriangularMatrix([[0, 0, 1],
                  [0, 0, 0],
                  [0, 0, 0]], dtype=bool)
```

## Indexing and assignment

PyCauset implements NumPy's indexing for every class. A key that is not a tuple indexes rows
(`M[0]` is row 0, `M[1:]`, `M[ [0, 2] ]`), and iterating a matrix gives its rows.

* **Basic keys**: integers (negative from the end), slices with any step, `...`. An integer drops
  its axis: `M[0, :]` is a vector.
* **Index arrays and masks**: 1-D integer arrays and 1-D boolean masks per axis, as in NumPy; two
  1-D index arrays pick elements pairwise (`M[rows, cols]`). A 2-D boolean mask of the matrix's
  shape (`M[M > 5]`) gives the selected elements as a vector, in row-major order.
* Index arrays of two or more dimensions (`M[np.ix_(r, c)]`) raise `IndexError`: write
  `M[r][:, c]`. `None` / `np.newaxis` raise `IndexError` too: matrices stay 2-D.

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
a structured matrix `ValueError`. A NumPy array is cast as NumPy's `astype` casts it, with a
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

## Block matrices (experimental)

!!! warning "Experimental"
    Block matrices are less tested than the rest of the library and most linear algebra is
    absent. Use a plain matrix for results you rely on.

`pc.matrix` of a 2-D grid whose elements are all matrices gives a
[`BlockMatrix`](../docs/classes/matrix/pycauset.BlockMatrix.md): a large matrix held as a grid of
smaller ones. A block matrix has no `.dot` method; its product is `@`.

```pycon
>>> P = pc.matrix([ [2.0, 3.0], [4.0, 5.0] ])
>>> BM = pc.matrix([ [pc.identity(2), P], [P, pc.identity(2)] ])
>>> BM.shape
(4, 4)
>>> BM[0, 2]
2.0
>>> np.asarray(BM @ BM)[0]
array([17., 21.,  4.,  6.])
```

What a block matrix offers and what it does not is in [[internals/Block Matrices|Block
Matrices]].

## Storage

A matrix lives in RAM or in a memory-mapped file, and `A.backing_file` says which: `":memory:"`
or a path. Small matrices live in RAM; a matrix above the memory threshold lives in a file, with
no change to your code. Setting the threshold and saving are in
[[guides/Storage and Memory|Storage and Memory]] and
[[guides/Saving and Loading Data|Saving and Loading Data]]. Whole-matrix results such as the
determinant are kept with the matrix, so asking twice computes once
([[internals/Memory and Data|Memory and Data]]).

## See also

- [[guides/Vector Guide|Vector Guide]]
- [[guides/Structured Operation Tables|Structured Operation Tables]]
- [[guides/NxM Support|Rectangular matrices]]
- [[guides/Value Bounds|Value Bounds]]
- [[guides/Differences from NumPy|Differences from NumPy]]
- [[guides/Lazy Evaluation|Lazy Evaluation]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
- [[docs/classes/matrix/index.md|Matrix classes]]
- [[internals/DType System|DType System]]
