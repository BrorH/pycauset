# NumPy Integration

PyCauset is meant to sit beside NumPy: arrays go in, results come out, and the two mix in one
expression. This page shows each way and what it costs, which is one copy of the data.

```pycon
>>> import numpy as np
>>> import pycauset as pc
>>> a = np.array([ [1.0, 2.0], [3.0, 4.0] ])
>>> A = pc.matrix(a)
>>> A
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
>>> np.asarray(A.dot(A))
array([[ 7., 10.],
       [15., 22.]])
```

[`pc.matrix(a)`](../docs/functions/pycauset.matrix.md) copies the array into a PyCauset matrix, and `np.asarray` copies a result back
out.

## From NumPy to PyCauset

Use [`pc.matrix`](../docs/functions/pycauset.matrix.md) for 2-D data and
[`pc.vector`](../docs/functions/pycauset.vector.md) for 1-D data (see the
[[guides/Vector Guide.md|Vector Guide]]). The data can be a NumPy array, nested lists, or
anything NumPy can turn into an array. Code written for NumPy can use
[`pc.array`](../docs/functions/pycauset.array.md) and
[`pc.asarray`](../docs/functions/pycauset.asarray.md), which take either shape.

The array's dtype is kept (`complex64` and `complex128` are named `complex64` and
`complex128` in PyCauset). Python integers in [`pc.matrix`](../docs/functions/pycauset.matrix.md) become int32 (wider if a value needs it), where NumPy would
use int64, to keep large matrices small. [`pc.asarray`](../docs/functions/pycauset.asarray.md) keeps NumPy's int64, and `dtype=` picks
any other. The [[guides/howto/Choose a dtype.md|Choose a dtype]] page covers the rest.

```pycon
>>> pc.matrix([ [1, 2] ]).dtype
'int32'
>>> pc.asarray([ [1, 2] ]).dtype
'int64'
```

### Structure from an array

An array holds values only. To get a structured matrix, say which kind you want:
[`pc.symmetric`](../docs/functions/pycauset.symmetric.md) for a symmetric matrix,
[`pc.causal_matrix`](../docs/functions/pycauset.causal_matrix.md) for a matrix of zeros and ones
above the diagonal, such as the order of a causal set ([[guides/Causal Sets.md|Causal Sets]]),
which it stores as bits, and [`pc.diag`](../docs/functions/pycauset.diag.md)
for a diagonal matrix. The constructor checks the values: [`pc.symmetric`](../docs/functions/pycauset.symmetric.md) raises `ValueError`
for an array that is not symmetric.

```pycon
>>> pc.symmetric(np.array([ [1.0, 2.0], [2.0, 4.0] ]))
SymmetricMatrix([[1., 2.],
                 [2., 4.]], dtype=float64)
>>> pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
TriangularMatrix([[0, 1, 1],
                  [0, 0, 1],
                  [0, 0, 0]], dtype=bool)
>>> pc.diag(np.array([1.0, 2.0, 3.0]))
DiagonalMatrix([[1., 0., 0.],
                [0., 2., 0.],
                [0., 0., 3.]], dtype=float64)
```

A causal matrix is zero on and below the diagonal, so PyCauset stores and returns it as a
triangular matrix. The [[guides/Matrix Guide.md|Matrix Guide]] lists every kind and its
constructor.

An import is one copy. A very large one goes to a file instead of RAM
([[guides/Storage and Memory.md|Storage and Memory]]).

## From PyCauset to NumPy

Call `np.asarray(M)` or `np.array(M)` on any PyCauset matrix or vector `M`.
[`pc.to_numpy`](../docs/functions/pycauset.to_numpy.md) does the same, and takes a `dtype=`:

```pycon
>>> C = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
>>> np.asarray(C)
array([[False,  True,  True],
       [False, False,  True],
       [False, False, False]])
>>> pc.to_numpy(A, dtype="float32")
array([[1., 2.],
       [3., 4.]], dtype=float32)
```

NumPy functions that accept an array also accept a PyCauset matrix, by exporting a copy each
time:

```pycon
>>> np.linalg.inv(A)
array([[-2. ,  1. ],
       [ 1.5, -0.5]])
```

For a result that PyCauset computes itself, such as [`pc.trace`](../docs/functions/pycauset.trace.md)
or [`pc.sum`](../docs/functions/pycauset.sum.md), call the PyCauset function: it needs no copy.

An export is always a copy: a bit matrix becomes a `bool` array and a symmetric matrix gets
both triangles, so NumPy could not read PyCauset's storage in place. `np.array(A, copy=False)`
raises `ValueError`. A product not yet computed is computed by its export
([[guides/Lazy Evaluation.md|Lazy Evaluation]]).

### The size guard

Keep large data in PyCauset and export small results, such as eigenvalues or one slice. An
export that would not fit in the free RAM raises `MemoryError`, so that a huge matrix is not
pulled into memory by accident. This holds for every kind of matrix: the array is a copy in
memory or there is none. For a matrix larger than the memory,
[`pc.convert_file`](../docs/functions/pycauset.convert_file.md) turns a saved matrix into a `.npy`
file, which `np.load(path, mmap_mode="r")` opens without reading it whole.
[`pc.set_export_max_bytes`](../docs/functions/pycauset.set_export_max_bytes.md) sets a lower
limit of your own. Here it is 1,000 bytes, and a 3,200-byte export is refused until
`allow_huge=True` says it is meant (it skips your limit and the safety margin, not the memory the
machine has):

```pycon
>>> pc.set_export_max_bytes(1000)
>>> Z = pc.zeros((20, 20))
>>> np.asarray(Z)
Traceback (most recent call last):
  ...
MemoryError: Export to NumPy (3200 bytes) exceeds the set_export_max_bytes ceiling (1000 bytes). Pass allow_huge=True to pycauset.to_numpy(...) to export anyway
>>> pc.to_numpy(Z, allow_huge=True).shape
(20, 20)
>>> pc.set_export_max_bytes(None)
```

`np.array_equal` and `np.array_equiv` are answered by PyCauset itself, without an export. NumPy's
own versions turn a refused export into `False`, which would call two equal matrices unequal.
Every other NumPy function behaves as it does for any object: it exports its operands, and the guard
applies.


## Mixing NumPy arrays and PyCauset matrices

The operators `+ - * /`, `.dot()` and the comparisons accept a NumPy array on either side. `A @ B`
is the same as `A.dot(B)`. The array is copied in for the operation, and the result is a PyCauset
matrix. Adding a vector to a matrix adds it to every row, as in NumPy:

```pycon
>>> A + np.array([10.0, 20.0])
DenseMatrix([[11., 22.],
             [13., 24.]], dtype=float64)
>>> np.array([10.0, 20.0]) + A
DenseMatrix([[11., 22.],
             [13., 24.]], dtype=float64)
>>> A.dot(np.array([1.0, 1.0]))
DenseVector([3., 7.], dtype=float64)
```

An in-place operator on the NumPy array (`a += M`), and `out=` given a NumPy array, raise
`TypeError`: PyCauset writes only into PyCauset objects. Write `a += np.asarray(M)` to stay in
NumPy, or `a = a + M` for a PyCauset result.

NumPy's element-wise functions, such as `np.sin` and `np.exp`, are called ufuncs (universal
functions). The math ones work on a PyCauset matrix or vector and compute in PyCauset, with
NumPy's values and result dtypes: no copy goes through RAM, and a triangle or diagonal keeps its
class when the function keeps 0 at 0 (`np.sin`, `np.sqrt`, `abs`). The same functions are
`pc.sin`, `pc.exp`, ... (the list: [[guides/Element-wise Math.md|Element-wise Math]]). Other
ufuncs (`np.spacing`, ...) are refused with a `TypeError` instead of exporting the
matrix silently:

```pycon
>>> np.sin(A)
DenseMatrix([[ 0.84147098,  0.90929743],
             [ 0.14112001, -0.7568025 ]], dtype=float64)
>>> np.spacing(A)
Traceback (most recent call last):
  ...
TypeError: operand type(s) all returned NotImplemented from __array_ufunc__...
```

## Checking a result against NumPy

When you want confidence in a result, compare it with NumPy's on a small case:

```pycon
>>> h = np.array([ [2.0, 1.0], [1.0, 3.0] ])
>>> np.allclose(np.asarray(pc.eigvalsh(pc.matrix(h))), np.linalg.eigvalsh(h))
True
```

The table in [[guides/Linear Algebra Operations.md|Linear Algebra Operations]] maps
`numpy.linalg` to PyCauset, and [[guides/Differences from NumPy.md|Differences from NumPy]] lists
the places where the answers differ on purpose.

## NumPy files: .npy and .npz

[`pc.save_npy`](../docs/functions/pycauset.save_npy.md) writes a matrix or vector as a `.npy`
file that NumPy reads, and returns the path; [`pc.load_npy`](../docs/functions/pycauset.load_npy.md)
reads one back:

```pycon
>>> np.load(pc.save_npy(A, "A.npy"))
array([[1., 2.],
       [3., 4.]])
```

A NumPy file holds the values and nothing else: a symmetric or diagonal matrix is written out
in full and comes back dense. `.npz` archives,
[`pc.convert_file`](../docs/functions/pycauset.convert_file.md) and the full list of what is
lost are in [[guides/Saving and Loading Data.md|Saving and Loading Data]].

## See also

- [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
- [[guides/Differences from NumPy.md|Differences from NumPy]]
- [[guides/Storage and Memory.md|Storage and Memory]]
- [[guides/Lazy Evaluation.md|Lazy Evaluation]]
