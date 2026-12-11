# Convert to and from NumPy

**Task:** bring NumPy data into PyCauset, hand results back to NumPy (for SciPy, matplotlib,
pandas), and mix the two in one expression.

## NumPy to PyCauset

```python
import numpy as np
import pycauset as pc

a = np.arange(6.0).reshape(2, 3)
M = pc.matrix(a)              # a copy: later changes to a do not reach M
a[0, 0] = 99.0
print(M[0, 0])                # 0.0
print(type(M).__name__, M.dtype, M.shape)   # DenseMatrix float64 (2, 3)

v = pc.vector(np.linspace(0.0, 1.0, 3))
print(v)                      # [0.  0.5 1. ]
```

The dtype is the array's. One difference: Python integers in nested lists become `int32` with
`pc.matrix` and `pc.vector` (NumPy makes them `int64`); `pc.asarray` follows NumPy exactly:

```python
print(pc.matrix([ [1, 2], [3, 4] ]).dtype)    # int32
print(pc.asarray([ [1, 2], [3, 4] ]).dtype)   # int64
print(pc.matrix(np.array([ [1, 2] ])).dtype)  # int64 (the array's own dtype)
```

To get a structure class rather than a dense matrix, use its constructor (`pc.symmetric(a)`,
`pc.causal_matrix(a)`, `pc.diag(v)`): see [[guides/howto/Build a Structured Matrix|Build a
matrix with a structure]].

## PyCauset to NumPy

```python
b = np.asarray(M)             # always a new array
print(type(b).__name__, b.dtype)                  # ndarray float64
print(pc.to_numpy(M, dtype=np.float32).dtype)     # float32

S = pc.symmetric(np.array([ [1.0, 2.0], [2.0, 1.0] ]))
print(np.asarray(S))          # the full square, both triangles
# [[1. 2.]
#  [2. 1.]]
C = pc.causal_matrix(4, seed=2)
print(np.asarray(C).dtype)    # bool: one byte per element in NumPy, one bit in PyCauset
```

An export is always a copy, and it is guarded: an array that would not fit in free RAM raises
`MemoryError` instead of pushing the machine into swap. `pc.set_export_max_bytes(limit)` sets a
lower ceiling of your own, and `pc.to_numpy(x, allow_huge=True)` skips the check on purpose.

## Mixing the two

NumPy arrays are accepted wherever a PyCauset matrix is, on either side of an operator, and the
result is a PyCauset object:

```python
I2 = pc.matrix([ [1.0, 0.0], [0.0, 1.0] ])
print(type(I2 + np.ones((2, 2))).__name__)   # DenseMatrix
print(type(np.ones(2) @ I2).__name__)        # DenseVector
```

NumPy's element-wise functions (`np.sin`, `np.exp`, ...) are not applied to PyCauset objects;
they raise `TypeError` rather than convert silently. Convert explicitly:

```python
try:
    np.sin(I2)
except TypeError:
    print("convert first")                   # convert first
W = pc.matrix(np.sin(np.asarray(I2)))
```

## Files

`.npy` and `.npz` files go both ways: `pc.save_npy`, `pc.save_npz`, `pc.load_npy`,
`pc.load_npz`, and `pc.convert_file` between `.pycauset`, `.npy` and `.npz`.

## Why

NumPy is the reference for values and dtypes, never a backend: no PyCauset call runs NumPy behind
the scenes, and every export is an explicit copy. That keeps the two worlds apart where it
matters. A PyCauset matrix can be a 62.5 GB file or a lazy view over bits; turning it into a
NumPy array silently would allocate the dense form, which is the thing PyCauset exists to avoid.
The guard and the refused ufuncs make that cost visible at the line that causes it.

## See also

- [[docs/functions/pycauset.matrix.md|pycauset.matrix]],
  [[docs/functions/pycauset.asarray.md|pycauset.asarray]],
  [[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]]
- [[docs/functions/pycauset.set_export_max_bytes.md|pycauset.set_export_max_bytes]],
  [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]
- [[guides/Numpy Integration|NumPy Integration]]
- [[guides/Differences from NumPy|Differences from NumPy]]
- [[guides/howto/Choose a dtype|Choose a dtype]]
