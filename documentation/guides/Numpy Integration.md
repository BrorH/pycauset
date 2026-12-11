# NumPy Integration

NumPy is PyCauset's reference: the same function names, the same dtypes and promotion rules
where possible, and every result checked against NumPy's. It is never PyCauset's backend. The
two meet at well-defined points: you import an array into PyCauset, you export a matrix to
NumPy, or you hand a NumPy array to a PyCauset operation. This page covers each, with what it
copies and what it costs.

```python
import os
import tempfile

import numpy as np
import pycauset as pc

a = np.array([ [1.0, 2.0], [3.0, 4.0] ])
A = pc.matrix(a)                         # NumPy -> PyCauset: one copy
print(type(A).__name__, A.dtype)         # DenseMatrix float64

B = A @ A                                # computed by the engine
b = np.asarray(B)                        # PyCauset -> NumPy: one copy
print(np.array_equal(b, a @ a))          # True
```

## From NumPy to PyCauset

| Function | Takes | Gives |
|---|---|---|
| [pycauset.matrix](../docs/functions/pycauset.matrix.md) | 2-D data | a matrix |
| [pycauset.vector](../docs/functions/pycauset.vector.md) | 1-D data | a vector |
| [pycauset.array](../docs/functions/pycauset.array.md) | 1-D or 2-D data (NumPy's `np.array`) | a vector or a matrix |
| [pycauset.asarray](../docs/functions/pycauset.asarray.md) | anything; a PyCauset object passes through unchanged | a vector or a matrix |

Data can be a NumPy array, nested lists or tuples, or anything NumPy can turn into an array.
The dtype is the array's, mapped to PyCauset's names:

| NumPy | PyCauset |
|---|---|
| `bool` | `bool` (bit-packed: one bit per element) |
| `int8` ... `int64`, `uint8` ... `uint64` | the same |
| `float16`, `float32`, `float64` | the same |
| `complex64`, `complex128` | `complex_float32`, `complex_float64` |

```python
print(pc.matrix(np.array([ [1, 2] ], dtype=np.uint16)).dtype)        # uint16
print(pc.matrix(np.array([ [1 + 2j, 0] ], dtype=np.complex64)).dtype) # complex_float32
print(pc.matrix(np.array([ [True, False] ])).dtype)                   # bool
print(pc.matrix([ [1, 2] ]).dtype)        # int32: Python ints, not NumPy's int64
print(pc.asarray([ [1, 2] ]).dtype)       # int64: asarray keeps NumPy's default
print(pc.matrix([ [1, 2] ], dtype="int8").dtype)                      # int8
```

The first `pc.matrix([ [1, 2] ])` is one of the deliberate differences: plain Python integers
become int32 (widened when a value needs more), because a matrix of a billion small counts in
int64 would be twice the size it needs to be. Pass `dtype=` when you want another.

### Structure from an array

An array carries values, not structure. To get a structured class, say which one; the
constructor checks the values against it:

```python
S = pc.symmetric(np.array([ [1.0, 2.0], [2.0, 4.0] ]))
print(type(S).__name__)                  # SymmetricMatrix: stores one triangle

C = pc.causal_matrix(np.triu(np.ones((4, 4), dtype=bool), 1))
print(type(C).__name__, C.dtype)         # TriangularMatrix bool: a chain of 4 elements

D = pc.diag(np.array([1.0, 2.0, 3.0]))
print(type(D).__name__)                  # DiagonalMatrix: stores 3 numbers

try:
    pc.symmetric(np.array([ [1.0, 2.0], [3.0, 4.0] ]))
except ValueError as e:
    print(e)                             # symmetric() input is not symmetric: A != A.T (within tolerance)
```

The [[guides/Matrix Guide.md|Matrix Guide]] lists every class and its constructor.

### What an import costs

An import is one copy into the engine's storage, in parallel above 1 MB. Rows that are
contiguous in memory are copied whole; a transposed (column-contiguous) array is copied in
32 x 32 tiles; any other strides element by element, and bools are packed into bits. An array
that is byte-swapped, unaligned or has odd strides (a struct field, `'>f8'`) is first
normalised by one NumPy copy. Whether the copy lives in RAM or in a file follows the memory
threshold ([[guides/Storage and Memory.md|Storage and Memory]]).

On a 4-vCPU Linux machine, importing a 1024 x 1024 float64 array takes 0.2 to 0.3 ms, against
0.6 ms for NumPy's own copy of it (BENCHMARKS.md, "Current numbers"). A transposed array is
the slow case: a strided copy, 3.7 ms against NumPy's 1.2 ms on a 10-core Windows PC (the
element-access table of the same file).

## From PyCauset to NumPy

Every matrix and vector implements NumPy's array protocol, so `np.asarray(M)`, `np.array(M)`
and any NumPy function that accepts an array work on it.
[[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]] does the same with two options:
`dtype=` and `allow_huge=`.

```python
C = pc.causal_matrix(4, seed=1)
c = np.asarray(C)
print(c.dtype, c.shape)                  # bool (4, 4): the bits unpacked
print(pc.to_numpy(A, dtype="float32").dtype)   # float32
print(np.linalg.det(A))                  # -2.0000000000000004: NumPy, on a copy
print(A.tolist())                        # [ [1.0, 2.0], [3.0, 4.0] ]
```

The export is always a new array, made by the engine for every class, dtype and view: a bit
matrix becomes a `bool` array, a transposed view its transpose, a symmetric matrix both
triangles. There are no NumPy views of PyCauset storage, because NumPy cannot read bit packing,
packed triangles or a pending scale factor. Asking for one fails loudly:

```python
try:
    np.array(A, copy=False)
except ValueError as e:
    print(e)                             # a pycauset matrix can't be exported to NumPy without a copy
```

### An export computes what was lazy

A lazy product is a recipe until something reads it, and an export reads every element. The
time of the product is spent there:

```python
rng = np.random.default_rng(0)
M = pc.matrix(rng.random((300, 300)))
P = M @ M
print(P.is_lazy)                         # True: nothing computed
p = np.asarray(P)                        # the product runs now
print(P.is_lazy)                         # False: computed once, kept
```

[[guides/Lazy Evaluation.md|Lazy Evaluation]] explains where this matters when you time code.

### The size guard

Exporting a 200 GB file-backed matrix would try to put 200 GB in RAM. An export that would not
fit in the free RAM raises `MemoryError` instead, and you can set a lower ceiling with
[[docs/functions/pycauset.set_export_max_bytes.md|set_export_max_bytes]].
`pc.to_numpy(M, allow_huge=True)` skips the guard on purpose.

```python
Z = pc.matrix(np.zeros((20, 20)))
previous = pc.set_export_max_bytes(1000)
try:
    np.asarray(Z)                        # 3200 bytes
except MemoryError as e:
    print("refused")                     # refused
print(pc.to_numpy(Z, allow_huge=True).shape)   # (20, 20)
pc.set_export_max_bytes(previous)
```

Keep large data in PyCauset operations and export small results: a spectrum, a row of sums, a
window `M[:100, :100]`.

## Mixing NumPy arrays and PyCauset objects

The operators `+ - * / @` and comparisons accept a NumPy array on either side. The array is
imported for the operation, the engine computes, and the result is a PyCauset object under
PyCauset's dtype rules:

```python
E = pc.matrix(np.arange(6.0).reshape(2, 3))
print(type(E + np.ones(3)).__name__)     # DenseMatrix: the row broadcast over both rows
print(type(np.ones(3) + E).__name__)     # DenseMatrix: from either side
print(A @ np.array([1.0, 1.0]))          # [3. 7.]: a PyCauset vector
```

NumPy's universal functions (`np.sin`, `np.exp`, `np.add(...)`, `np.abs`) are refused with a
`TypeError`. A ufunc would pull the whole matrix into RAM behind your back, and on a file-backed
matrix that is the wrong default. Convert explicitly when you want NumPy to compute:

```python
try:
    np.sin(A)
except TypeError as e:
    print(e)                             # operand 'pycauset._pycauset.DenseMatrix' does not support ufuncs (__array_ufunc__=None)

sinA = pc.matrix(np.sin(pc.to_numpy(A)))   # explicit: export, compute, import
```

For the same reason NumPy's in-place operators on an ndarray (`x += A`, `-=`, `*=`, `@=`)
raise: NumPy runs them as ufuncs writing into `x`. Write `x = x + A` to get a PyCauset result,
or `x += np.asarray(A)` to keep the ndarray.

NumPy functions that are not ufuncs (`np.linalg.det`, `np.mean`, `np.trace`) accept PyCauset
objects through the array protocol, which means an export copy each time. `np.mean(v)` and
`np.sum(v)` call the object's own method, so they run in the engine.

## Checking a result against NumPy

PyCauset's own tests compare every operation with NumPy, and your code can do the same on a
small case before you scale it up:

```python
rng = np.random.default_rng(1)
x = rng.standard_normal((50, 50))
y = x + x.T
w_pc = pc.eigvalsh(pc.matrix(y))
w_np = np.linalg.eigvalsh(y)
np.testing.assert_allclose(np.asarray(w_pc), w_np, rtol=1e-10, atol=1e-10)
print("eigvalsh agrees with NumPy")      # eigvalsh agrees with NumPy
```

The function names line up with NumPy's: the table in
[[guides/Linear Algebra Operations.md|Linear Algebra Operations]] maps `numpy.linalg` to
PyCauset, and [[guides/Differences from NumPy.md|Differences from NumPy]] lists the places where
the answers differ on purpose (integers widen instead of wrapping, float32 is kept against
float64, `eig` is always complex).

## NumPy files: .npy and .npz

| Function | Does |
|---|---|
| [save_npy](../docs/functions/pycauset.save_npy.md) / [load_npy](../docs/functions/pycauset.load_npy.md) | write or read one `.npy` array |
| [save_npz](../docs/functions/pycauset.save_npz.md) / [load_npz](../docs/functions/pycauset.load_npz.md) | write or read one array of a `.npz` archive, by `key` |
| [convert_file](../docs/functions/pycauset.convert_file.md) | convert between `.pycauset`, `.npy` and `.npz`, in any direction |

```python
with tempfile.TemporaryDirectory() as d:
    pc.save_npy(A, os.path.join(d, "A.npy"))
    print(np.load(os.path.join(d, "A.npy")).tolist())   # [ [1.0, 2.0], [3.0, 4.0] ]

    np.savez(os.path.join(d, "bundle.npz"), vec=np.arange(4.0), other=np.zeros(2))
    v = pc.load_npz(os.path.join(d, "bundle.npz"), key="vec")
    print(type(v).__name__, v)           # DenseVector [0. 1. 2. 3.]

    pc.save(pc.identity(3), os.path.join(d, "I.pycauset"))
    pc.convert_file(os.path.join(d, "I.pycauset"), os.path.join(d, "I.npy"))
    print(np.load(os.path.join(d, "I.npy")).trace())    # 3.0
```

A `.npy` file holds a dense array, so writing one is an export: the same size guard applies,
and a structured matrix is written out in full (the identity above becomes nine numbers). The
`.pycauset` format keeps the class, the dtype and the metadata;
[[guides/Saving and Loading Data.md|Saving and Loading Data]] covers it.

## See also

- [[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]]
- [[docs/functions/pycauset.asarray.md|pycauset.asarray]]
- [[docs/functions/pycauset.set_export_max_bytes.md|pycauset.set_export_max_bytes]]
- [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]
- [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
- [[guides/Differences from NumPy.md|Differences from NumPy]]
- [[guides/Storage and Memory.md|Storage and Memory]]
- [[guides/Lazy Evaluation.md|Lazy Evaluation]]
