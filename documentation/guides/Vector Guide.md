# Vector Guide

A PyCauset vector is NumPy's 1-D array: shape `(n,)`, a dtype, and storage in RAM or a
memory-mapped file. It is not a 1 x n matrix, though `v.T` gives you one. Vectors are what the
iterative solvers multiply, what `diagonal` and `svdvals` return, and what `M @ v` produces, so
most work with them is arithmetic, products and conversion to NumPy.

```python
import pycauset as pc
import numpy as np

v = pc.vector([1, 2, 3])
print(repr(v))                  # DenseVector([1, 2, 3], dtype=int32)
print(v.shape, v.dtype)         # (3,) int32
```

## Making a vector

[[docs/functions/pycauset.vector.md|pycauset.vector]] takes 1-D data: a list, a tuple, a NumPy
array, or another vector. [[docs/functions/pycauset.zeros.md|zeros]],
[[docs/functions/pycauset.ones.md|ones]] and [[docs/functions/pycauset.empty.md|empty]] with an
integer shape give a vector.

```python
print(pc.zeros(3))                          # [0. 0. 0.]
print(pc.ones(3, dtype="int8"))             # [1 1 1]
print(pc.vector(np.arange(4.0)))            # [0. 1. 2. 3.]
print(pc.vector([1, 2, 3], dtype="uint64").dtype)            # uint64
print(pc.vector([1 + 2j, 3 - 4j], dtype="complex64").dtype)  # complex_float32

b = pc.vector([True, False, True])
print(repr(b))                  # DenseVector([1, 0, 1], dtype=bool)   (1 bit per element)
```

Every dtype of the [[guides/Matrix Guide|Matrix Guide]] is available, with the same defaults:
Python integers are `int32` (NumPy: `int64`), a NumPy array keeps its dtype, and `dtype=` casts.
A bool vector prints as 1 and 0 but is bool (`np.asarray(b)` is a NumPy bool array).

`pc.vector(a, storage="disk")` puts the vector in a file whatever its size, and
`max_in_ram_bytes=` puts it in a file when it is larger than that; otherwise the memory threshold
decides, as for matrices ([[guides/Storage and Memory|Storage and Memory]]).

### Unit vectors

A [[docs/classes/vector/pycauset.UnitVector.md|UnitVector]] is a basis vector: one 1, zeros
elsewhere. It stores only its length and the index of the 1.

```python
u = pc.UnitVector(5, 2)
print(repr(u))                  # UnitVector([0., 0., 1., 0., 0.], dtype=float64)
print(u[2], u[0])               # 1.0 0.0
print(type(u * 2).__name__)     # DenseVector (arithmetic gives an ordinary vector)
```

Arithmetic with a unit vector gives a dense vector of the dtype the same operation on a dense
vector of its dtype gives: `pc.UnitVector(3, 0, "int8") * 2` is `int8`, `* 2.5` and `/ 2` are
`float64`.

## Arithmetic

`+`, `-`, `*` and `/` are element-wise, between two vectors of the same length, a vector and a
1-D NumPy array, or a vector and a scalar, on either side; unary `-` too. Result dtypes are
NumPy's, with PyCauset's rule that integers never wrap
([[guides/Value Bounds|Value Bounds]]).

```python
v = pc.vector([1, 2, 3])
w = pc.vector([4, 5, 6])
print(v + w, v * w, 10 - v, -v)        # [5 7 9] [ 4 10 18] [9 8 7] [-1 -2 -3]
print(v / 2, (v / 2).dtype)            # [0.5 1.  1.5] float64
print(v + np.array([10, 10, 10]))      # [11 12 13]   (a PyCauset vector)
print(pc.vector([1, 2]) + pc.vector([0.5, 0.5]))   # [1.5 2.5]

i8 = pc.vector(np.array([100, 100], dtype=np.int8))
print((i8 + i8).dtype)                 # int16 (NumPy: int8, wrapping to -56)
print((b + b).dtype, (b * 300).dtype)  # int8 int16 (bool counts: True + True is 2)
```

A list is not an operand (`v + [1, 2, 3]` raises `TypeError`, as Python would otherwise compare
or concatenate); wrap it in `np.array` or `pc.vector`.

## Products

| expression | result |
|---|---|
| `v @ w`, `pc.dot(v, w)`, `v.dot(w)` | the dot product, a Python number |
| `pc.vecdot(v, w)` | `sum(conj(v) * w)`, the complex inner product |
| `v @ w.T`, `pc.outer(v, w)` | the outer product, a `DenseMatrix` |
| `pc.cross(v, w)` | the cross product of two 3-vectors |
| `M @ v` | a vector of length `M.shape[0]` |
| `v @ M` | a vector of length `M.shape[1]` |

```python
print(v @ w, pc.dot(v, w), type(pc.dot(v, w)).__name__)   # 32 32 int
print(pc.vecdot(pc.vector([1 + 1j, 2]), pc.vector([1j, 1])))   # (3+1j)
print(v @ w.T)
# [[ 4  5  6]
#  [ 8 10 12]
#  [12 15 18]]
print(pc.cross(pc.vector([1, 0, 0]), pc.vector([0, 1, 0])))   # [0 0 1]

M = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
x = pc.vector([1.0, 1.0])
print(M @ x, x @ M)                    # [3. 7.] [4. 6.]
```

A dot product of integer or bool vectors is an exact Python `int` (never wrapped; `OverflowError`
past 64 bits), of real vectors a `float`, with a complex operand a `complex`. An integer outer
product widens like any integer result: two `int8` vectors holding 100 give `int16`. The outer
product of two bool vectors is a bool matrix (logical AND).

## Transposition: `(n,)` and `(1, n)`

`v.T` is a row: a `(1, n)` view of the same storage, nothing copied. `v.T.T` is the plain vector
again. The shapes follow NumPy's rules for a 1-D array and a `(1, n)` matrix:

```python
print(v.shape, v.T.shape, v.T.T.shape)    # (3,) (1, 3) (3,)
print(v.T @ w)                            # 32   (row times column)
print((v.T @ pc.ones((3, 2))).shape)      # (1, 2)
print((v + w.T).shape)                    # (1, 3)
```

* `v.T @ w` is the dot product; `v @ w.T` the outer product.
* `v.T @ w.T` raises `ValueError` when the left row is longer than 1, as NumPy's
  `(1, n) @ (1, m)`.
* An element-wise operation where either vector is transposed has NumPy's shape `(1, n)`; two
  plain vectors give `(n,)`.
* `pc.solve(A, v.T)` and `pc.lstsq` read `v.T` as the `(1, n)` matrix it is.

## Indexing

Vectors take NumPy's 1-D keys: integers, slices with any step, index arrays, lists and boolean
masks, for reading and writing. A slice is a copy.

```python
v[0] = 7
print(v, v[1:], v[::-1], v[v > 2], v[ [0, 2] ])   # [7 2 3] [2 3] [3 2 7] [7 3] [7 3]
```

## Reductions and NumPy

`v.sum()`, `v.mean()`, `v.max()`, `v.min()`, `v.any()` and `v.all()` are NumPy's;
`np.asarray(v)` and [[docs/functions/pycauset.to_numpy.md|pc.to_numpy(v)]] copy it into a NumPy
array (refusing one that would not fit in free RAM unless `allow_huge=True`).

```python
print(v.sum(), v.max(), np.asarray(v))   # 12 7 [7 2 3]
```

NumPy's ufuncs do not apply to a PyCauset vector (`np.sin(v)` raises `TypeError`): convert with
`np.asarray(v)` first ([[guides/Numpy Integration|NumPy Integration]]).

## Saving

`pc.save(v, path)` and `pc.load(path)` work for vectors as for matrices
([[guides/Saving and Loading Data|Saving and Loading Data]]).

```python
import os
import tempfile

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "v.pycauset")
    pc.save(v, path)
    back = pc.load(path)
    print(repr(back))                    # DenseVector([7, 2, 3], dtype=int32)
```

## See also

- [[docs/functions/pycauset.vector.md|pycauset.vector]]
- [[docs/classes/vector/pycauset.DenseVector.md|pycauset.DenseVector]]
- [[docs/classes/vector/pycauset.UnitVector.md|pycauset.UnitVector]]
- [[docs/functions/pycauset.dot.md|pycauset.dot]], [[docs/functions/pycauset.outer.md|pycauset.outer]], [[docs/functions/pycauset.vecdot.md|pycauset.vecdot]]
- [[guides/Matrix Guide|Matrix Guide]]
- [[guides/Value Bounds|Value Bounds]]
- [[internals/DType System|DType System]]
