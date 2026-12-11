# NumPy Integration

This page shows how to move data between NumPy and PyCauset, and what each move costs. There
are three: you bring an array into PyCauset, you take a matrix out to NumPy, or you combine a
NumPy array with a PyCauset matrix in one expression. Each one copies the data, and the copy is
the only cost.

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

`pc.matrix(a)` copies the array into a PyCauset matrix. `A.dot(A)` is the matrix product, and
`np.asarray` copies a PyCauset matrix back out as an array.

## From NumPy to PyCauset

Use [`pc.matrix`](../docs/functions/pycauset.matrix.md) for 2-D data and
[`pc.vector`](../docs/functions/pycauset.vector.md) for 1-D data (see the
[[guides/Vector Guide.md|Vector Guide]]). The data can be a NumPy array, nested lists, or
anything NumPy can turn into an array. [`pc.array`](../docs/functions/pycauset.array.md) and
[`pc.asarray`](../docs/functions/pycauset.asarray.md) do the same for either shape, and exist
for code written against NumPy; `pc.asarray` returns a PyCauset object unchanged.

Dtypes keep NumPy's names, except that `complex64` and `complex128` are `complex_float32` and
`complex_float64`:

```pycon
>>> pc.matrix(np.array([ [1 + 2j, 0] ], dtype=np.complex64)).dtype
'complex_float32'
```

Python integers in `pc.matrix` become int32 (wider if a value needs it), where NumPy would
use int64, to keep large matrices small. `pc.asarray` keeps NumPy's int64, and `dtype=` picks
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
[`pc.causal_matrix`](../docs/functions/pycauset.causal_matrix.md) for the relation of a causal
set (a 1 where one element precedes another), and [`pc.diag`](../docs/functions/pycauset.diag.md)
for a diagonal matrix. The constructor checks that the values fit: `pc.symmetric` raises
`ValueError` for an array that is not symmetric.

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

An import is one copy into PyCauset's own storage; a transposed array is the slowest case.
Whether the copy lives in RAM or in a file follows the memory threshold
([[guides/Storage and Memory.md|Storage and Memory]]).

## From PyCauset to NumPy

Call `np.asarray(M)` or `np.array(M)` on any PyCauset matrix or vector `M`.
[`pc.to_numpy`](../docs/functions/pycauset.to_numpy.md) does the same and takes two options:

| Option | Meaning |
|---|---|
| `dtype=` | the dtype of the array |
| `allow_huge=True` | export even when the array would not fit in free RAM (see below) |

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

An export is always a copy, whatever the kind of matrix: a bit matrix becomes a `bool` array, a
transposed matrix becomes its transpose, and a symmetric matrix becomes both triangles. NumPy
cannot read PyCauset's packed storage, so an export without a copy is refused. In NumPy 2:

```pycon
>>> np.array(A, copy=False)
Traceback (most recent call last):
  ...
ValueError: a pycauset matrix can't be exported to NumPy without a copy
```

A large product is computed when it is first read, and an export reads every element, so the
time of the product is spent in the export ([[guides/Lazy Evaluation.md|Lazy Evaluation]]).

### The size guard

An export of a matrix that would not fit in the free RAM raises `MemoryError`, so that a matrix
stored in a file is not pulled into memory by accident.
[`pc.set_export_max_bytes`](../docs/functions/pycauset.set_export_max_bytes.md) sets a lower
limit. To export anyway, pass `allow_huge=True`:

```pycon
>>> Z = pc.zeros((20, 20))
>>> pc.to_numpy(Z, allow_huge=True).shape
(20, 20)
```

Keep large data in PyCauset and export a small result, such as the eigenvalues or one slice.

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

NumPy's element-wise functions, such as `np.sin` and `np.exp`, are called ufuncs (universal
functions). They are refused for a PyCauset matrix with a `TypeError`, because a ufunc would
copy the whole matrix into RAM without saying so. To use one, export, compute and import:

```pycon
>>> np.sin(A)
Traceback (most recent call last):
  ...
TypeError: operand ... does not support ufuncs ...
>>> pc.matrix(np.sin(np.asarray(A)))
DenseMatrix([[ 0.84147098,  0.90929743],
             [ 0.14112001, -0.7568025 ]], dtype=float64)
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

A `.npy` file holds one NumPy array, and a `.npz` file is an archive of several, each under a
name (its `key`). PyCauset's own format, `.pycauset`, also keeps the kind of matrix and its
dtype ([[guides/The PyCauset File Format.md|The PyCauset File Format]]).

| Function | Does |
|---|---|
| [`pc.save_npy`](../docs/functions/pycauset.save_npy.md) / [`pc.load_npy`](../docs/functions/pycauset.load_npy.md) | write or read one `.npy` array |
| [`pc.save_npz`](../docs/functions/pycauset.save_npz.md) / [`pc.load_npz`](../docs/functions/pycauset.load_npz.md) | write or read one array of a `.npz` archive, by `key` |
| [`pc.convert_file`](../docs/functions/pycauset.convert_file.md) | convert between `.pycauset`, `.npy` and `.npz`, in any direction |

The examples write into a temporary directory, named `d`:

```python
import tempfile

d = tempfile.mkdtemp() + "/"
```

`pc.save_npy` returns the path it wrote:

```pycon
>>> path = pc.save_npy(A, d + "A.npy")
>>> np.load(path)
array([[1., 2.],
       [3., 4.]])
```

To convert a file, save a matrix with [`pc.save`](../docs/functions/pycauset.save.md) and
convert it:

```pycon
>>> pc.save(pc.identity(3), d + "I.pycauset")
>>> path = pc.convert_file(d + "I.pycauset", d + "I.npy")
>>> np.load(path)
array([[1., 0., 0.],
       [0., 1., 0.],
       [0., 0., 1.]])
```

A `.npy` file holds a dense array, so writing one is an export: the size guard applies, and a
diagonal or identity matrix is written with all its zeros. For those, use `.pycauset`
([[guides/Saving and Loading Data.md|Saving and Loading Data]]).

## See also

- [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
- [[guides/Differences from NumPy.md|Differences from NumPy]]
- [[guides/Storage and Memory.md|Storage and Memory]]
- [[guides/Lazy Evaluation.md|Lazy Evaluation]]
