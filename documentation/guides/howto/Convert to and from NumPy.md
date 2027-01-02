# Convert to and from NumPy

Bring NumPy data into PyCauset, hand results back to NumPy (for SciPy, matplotlib or pandas),
and mix the two in one expression.

## NumPy to PyCauset

[`pc.matrix`](../../docs/functions/pycauset.matrix.md) and
[`pc.vector`](../../docs/functions/pycauset.vector.md) take a NumPy array, or a nested list, and
copy it. A later change to the array does not reach the matrix:

```pycon
>>> import numpy as np
>>> import pycauset as pc
>>> a = np.array([ [1.0, 2.0], [3.0, 4.0] ])
>>> M = pc.matrix(a)
>>> a[0, 0] = 99.0
>>> M
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
>>> pc.vector(np.linspace(0.0, 1.0, 3))
DenseVector([0. , 0.5, 1. ], dtype=float64)
```

The dtype is the array's. From a nested list of Python integers, `pc.matrix` and `pc.vector`
make `int32`, where NumPy makes `int64`;
[`pc.asarray`](../../docs/functions/pycauset.asarray.md) follows NumPy exactly:

```pycon
>>> pc.matrix([ [1, 2], [3, 4] ])
DenseMatrix([[1, 2],
             [3, 4]], dtype=int32)
>>> pc.asarray([ [1, 2], [3, 4] ])
DenseMatrix([[1, 2],
             [3, 4]], dtype=int64)
```

For a symmetric, triangular, diagonal or causal matrix, pass the array to that structure's
function instead (`pc.symmetric(a)`, `pc.diag(v)`, `pc.causal_matrix(a)`):
[[guides/howto/Build a Structured Matrix|Build a matrix with a structure]].

## PyCauset to NumPy

`np.asarray` gives a new NumPy array with the values, and
[`pc.to_numpy`](../../docs/functions/pycauset.to_numpy.md) does the same with options, such as
the dtype:

```pycon
>>> np.asarray(M)
array([[1., 2.],
       [3., 4.]])
>>> pc.to_numpy(M, dtype=np.float32)
array([[1., 2.],
       [3., 4.]], dtype=float32)
```

A structured matrix comes out as the full square array, and a causal matrix as a `bool` array,
one byte per element where PyCauset stored one bit:

```pycon
>>> np.asarray(pc.symmetric([ [1.0, 2.0], [2.0, 1.0] ]))
array([[1., 2.],
       [2., 1.]])
>>> np.asarray(pc.causal_matrix([ [0, 1], [0, 0] ]))
array([[False,  True],
       [False, False]])
```

An export is always a copy, and an array that would not fit in free RAM raises `MemoryError`
instead of pushing the machine into swap. For a matrix larger than the memory, save it, turn the
file into a `.npy` with [`pc.convert_file`](../../docs/functions/pycauset.convert_file.md) and open
that with `np.load(path, mmap_mode="r")`. Two options change the check:

| option | effect |
|---|---|
| [`pc.set_export_max_bytes(limit)`](../../docs/functions/pycauset.set_export_max_bytes.md) | sets a lower limit of your own |
| `allow_huge=True`, in [`pc.to_numpy`](../../docs/functions/pycauset.to_numpy.md) | skips that limit and the safety margin, not the memory the machine has free |

## Mixing the two

A NumPy array can stand wherever a PyCauset matrix or vector can, on either side of an
operator, and the result is a PyCauset object:

```pycon
>>> M + np.ones((2, 2))
DenseMatrix([[2., 3.],
             [4., 5.]], dtype=float64)
>>> M.dot(np.ones(2))
DenseVector([3., 7.], dtype=float64)
```

(`M @ np.ones(2)` is the same product.) An in-place operator on the NumPy array (`a += M`),
and `out=` given a NumPy array, raise `TypeError`: PyCauset writes only into PyCauset objects.
Write `a += np.asarray(M)` to stay in NumPy, or `a = a + M` for a PyCauset result.

NumPy's element-wise math functions, such as `np.sin` and `np.exp`, compute in PyCauset and return a PyCauset object (`pc.sin`, `pc.exp`, ... are
the same functions):

```pycon
>>> np.sin(M)
DenseMatrix([[ 0.84147098,  0.90929743],
             [ 0.14112001, -0.7568025 ]], dtype=float64)
```

## Files

NumPy's `.npy` and `.npz` files can be read and written directly, without going through an
array:

| function | does |
|---|---|
| [`pc.save_npy(x, path)`](../../docs/functions/pycauset.save_npy.md) | writes a matrix or vector to a `.npy` file |
| [`pc.save_npz(x, path)`](../../docs/functions/pycauset.save_npz.md) | writes it to a `.npz` archive |
| [`pc.load_npy(path)`](../../docs/functions/pycauset.load_npy.md) | reads a `.npy` file as a matrix or vector |
| [`pc.load_npz(path, key=...)`](../../docs/functions/pycauset.load_npz.md) | reads the array named `key` of a `.npz` archive (the alphabetically first by default) |
| [`pc.convert_file(src, dst)`](../../docs/functions/pycauset.convert_file.md) | converts between PyCauset's own format ([[guides/The PyCauset File Format|The PyCauset File Format]]), `.npy` and `.npz` |

```python
import os
import tempfile

path = os.path.join(tempfile.mkdtemp(), "m.npy")
pc.save_npy(M, path)
```

```pycon
>>> pc.load_npy(path)
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
```

## Why

A PyCauset matrix can be larger than RAM, so exporting it can fail; that is why an export is
an explicit copy.

## See also

- [[docs/functions/pycauset.matrix.md|pycauset.matrix]],
  [[docs/functions/pycauset.asarray.md|pycauset.asarray]],
  [[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]]
- [[docs/functions/pycauset.set_export_max_bytes.md|pycauset.set_export_max_bytes]],
  [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]
- [[guides/Numpy Integration|NumPy Integration]]
- [[guides/Differences from NumPy|Differences from NumPy]]
- [[guides/howto/Choose a dtype|Choose a dtype]]
