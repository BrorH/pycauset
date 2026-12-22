# Vector Guide

A PyCauset vector is what NumPy calls a 1-D array: you add them, scale them and take dot
products, with NumPy's names.

```pycon
>>> import pycauset as pc
>>> v = pc.vector([1, 2, 3])
>>> w = pc.vector([4, 5, 6])
>>> v + w
DenseVector([5, 7, 9], dtype=int32)
>>> v.dot(w)
32
>>> v.shape
(3,)
```

`v @ w` is the same product as `v.dot(w)`. A list of Python integers gives `int32`, where
NumPy gives `int64`, to keep integer data small; [[guides/Matrix Guide|Matrix Guide]] explains
the dtypes.

## Making a vector

[`pc.vector`](../docs/functions/pycauset.vector.md) takes 1-D data (a list, a tuple, a NumPy
array or another vector), and an optional `dtype`.
[`pc.zeros`](../docs/functions/pycauset.zeros.md) and [`pc.ones`](../docs/functions/pycauset.ones.md)
with an integer give a vector of that length.

```pycon
>>> pc.zeros(3)
DenseVector([0., 0., 0.], dtype=float64)
>>> pc.ones(3)
DenseVector([1., 1., 1.], dtype=float64)
>>> pc.vector([1.5, 2.5], dtype="float32")
DenseVector([1.5, 2.5], dtype=float32)
```

A vector that does not fit in the free RAM (less a reserve, or past a memory limit if you set one)
lives in a file instead of RAM, with no change to your code ([[guides/Storage and Memory|Storage and Memory]]).

### Unit vectors

A [`UnitVector`](../docs/classes/vector/pycauset.UnitVector.md) is a basis vector: a 1 at one
index and zeros elsewhere, the vector you multiply by to pick one column of a matrix.
[`pc.UnitVector(length, index)`](../docs/classes/vector/pycauset.UnitVector.md) stores only those two numbers, so a unit vector of any length
costs nothing.

```pycon
>>> u = pc.UnitVector(5, 2)
>>> u
UnitVector([0., 0., 1., 0., 0.], dtype=float64)
>>> M = pc.matrix([ [1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0] ])
>>> M.dot(u)
DenseVector([3., 8.], dtype=float64)
```

A third argument sets the dtype, as in `UnitVector(3, 0, "int8")`. Arithmetic with a unit vector
gives an ordinary [`DenseVector`](../docs/classes/vector/pycauset.DenseVector.md).

## Arithmetic

`+`, `-`, `*` and `/` are element-wise, between two vectors of the same length or a vector and
a scalar, on either side. A 1-D NumPy array is also an operand, and the result has NumPy's
dtype.

```pycon
>>> v * w
DenseVector([ 4, 10, 18], dtype=int32)
>>> 10 - v
DenseVector([9, 8, 7], dtype=int32)
>>> v / 2
DenseVector([0.5, 1. , 1.5], dtype=float64)
```

A Python list or tuple is an operand as NumPy reads it (`np.asarray`): `v + [1, 2, 3]` and `M < [[1, 2], [3, 4]]` work
as they do on NumPy arrays.

Integers never wrap ([[guides/Value Bounds|Value Bounds]]). Where NumPy's `int8` sum of 100 and
100 wraps to -56, PyCauset widens:

```pycon
>>> import numpy as np
>>> i8 = pc.vector(np.array([100, 100], dtype=np.int8))
>>> i8 + i8
DenseVector([200, 200], dtype=int16)
```

Bool vectors differ from NumPy too. NumPy's `True + True` on arrays stays `True`; PyCauset
adds them as counts, giving 2 ([[guides/Differences from NumPy|Differences from NumPy]]):

```pycon
>>> b = pc.vector([True, False, True])
>>> b + b
DenseVector([2, 0, 2], dtype=int8)
```

## Products

```pycon
>>> v.dot(w)
32
>>> pc.outer(v, w)
DenseMatrix([[ 4,  5,  6],
             [ 8, 10, 12],
             [12, 15, 18]], dtype=int32)
>>> pc.cross(pc.vector([1, 0, 0]), pc.vector([0, 1, 0]))
DenseVector([0, 0, 1], dtype=int32)
>>> M = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> x = pc.vector([1.0, 1.0])
>>> M.dot(x)
DenseVector([3., 7.], dtype=float64)
>>> x.dot(M)
DenseVector([4., 6.], dtype=float64)
```

| expression | result |
|---|---|
| [`v.dot(w)`](../docs/classes/vector/pycauset.VectorBase.md#dot-product), [`pc.dot(v, w)`](../docs/functions/pycauset.dot.md) | the dot product, a Python number |
| [`pc.vecdot(v, w)`](../docs/functions/pycauset.vecdot.md) | `sum(conj(v) * w)`, the complex inner product |
| [`pc.outer(v, w)`](../docs/functions/pycauset.outer.md), `v.dot(w.T)` | the outer product, a [`DenseMatrix`](../docs/classes/matrix/pycauset.DenseMatrix.md) |
| [`pc.cross(v, w)`](../docs/functions/pycauset.cross.md) | the cross product of two 3-vectors |
| `M.dot(x)` | a vector of length `M.shape[0]` |
| `x.dot(M)` | a vector of length `M.shape[1]` |

`M @ x` is the same as `M.dot(x)`. [`pc.vecdot`](../docs/functions/pycauset.vecdot.md) conjugates its first argument, so a complex
vector with itself gives its squared length:

```pycon
>>> z = pc.vector([1j, 1])
>>> pc.vecdot(z, z)
(2+0j)
```

A dot product of integer vectors is exact: it never wraps ([[guides/Value Bounds|Value
Bounds]]).

## Rows: `v.T`

In NumPy, `v.T` of a 1-D array is the same array, so an outer product needs `np.outer` or a
reshape. In PyCauset `v.T` is a row vector, of shape `(1, n)`, so products read as they do on
paper: a row times a column is a number, a column times a row a matrix. The double brackets in
the output mark the row; `v.T.T` is the plain vector again.

```pycon
>>> v.T
DenseVector([[1, 2, 3]], dtype=int32)
>>> v.T.shape
(1, 3)
>>> v.T.dot(w)
32
>>> v.T.dot(pc.ones((3, 2)))
DenseVector([[6., 6.]], dtype=float64)
```

A row times a matrix gives a row, and `v.dot(w.T)` is the outer product. An element-wise
operation with a row in it gives a row.

## Indexing

Vectors take NumPy's 1-D keys: integers, slices with any step, index arrays, lists and boolean
masks, for reading and writing. A slice is a copy, where NumPy's is a view.

```pycon
>>> p = pc.vector([5, 6, 7])
>>> p[0] = 9
>>> p
DenseVector([9, 6, 7], dtype=int32)
>>> p[::-1]
DenseVector([7, 6, 9], dtype=int32)
>>> p[p > 6]
DenseVector([9, 7], dtype=int32)
>>> p[ [0, 2] ]
DenseVector([9, 7], dtype=int32)
```

## Reductions and NumPy

The reductions `v.sum()`, `v.mean()`, `v.max()`, `v.min()`, `v.any()` and `v.all()` work as
NumPy's do (they are listed on the
[`VectorBase`](../docs/classes/vector/pycauset.VectorBase.md) page).
`np.asarray(v)` and [`pc.to_numpy(v)`](../docs/functions/pycauset.to_numpy.md) copy a vector
into a NumPy array.

```pycon
>>> v.sum()
6
>>> v.mean()
2.0
>>> np.asarray(v)
array([1, 2, 3], dtype=int32)
```

NumPy's ufuncs do not apply to a PyCauset vector (`np.sin(v)` raises `TypeError`): convert with
`np.asarray(v)` first ([[guides/Numpy Integration|NumPy Integration]]).

## Saving

[`pc.save`](../docs/functions/pycauset.save.md) and [`pc.load`](../docs/functions/pycauset.load.md)
work for vectors as for matrices ([[guides/Saving and Loading Data|Saving and Loading Data]]):

```pycon
>>> pc.save(v, "v.pycauset")
>>> pc.load("v.pycauset")
DenseVector([1, 2, 3], dtype=int32)
```

## See also

- [[docs/functions/pycauset.vector.md|pycauset.vector]]
- [[docs/classes/vector/pycauset.DenseVector.md|pycauset.DenseVector]]
- [[docs/classes/vector/pycauset.UnitVector.md|pycauset.UnitVector]]
- [[docs/functions/pycauset.dot.md|pycauset.dot]], [[docs/functions/pycauset.outer.md|pycauset.outer]], [[docs/functions/pycauset.vecdot.md|pycauset.vecdot]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/Value Bounds|Value Bounds]]: how integer results are sized
