# Quickstart

Ten minutes with PyCauset: a few matrices, a causal set of 2,000 elements, a product that is
not computed until you need it, and a matrix that lives in a file. Each section shows one of
the four ideas the library is built on. Every block on this page runs as written, top to
bottom, in about half a second.

## Install

```bash
pip install pycauset
```

Python 3.10 or later on 64-bit Windows or Linux ([[guides/Installation|Installation]] has
the details and the source build). Import PyCauset before NumPy in every script: the two load
separate BLAS libraries, and NumPy's, loaded first, slows PyCauset's linear algebra.

## 1. It reads like NumPy

```python
import pycauset as pc   # first, then NumPy
import numpy as np

A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
v = pc.vector([1.0, 2.0])

print(A @ v)             # [6. 8.]
print(pc.solve(A, v))    # [0.1 0.6]
print(pc.det(A))         # 10.0
print(A.T)
# [[4. 2.]
#  [1. 3.]]
print(repr(2 * A + 1))
# DenseMatrix([[9., 3.],
#              [5., 7.]], dtype=float64)
```

The names, the operators, the broadcasting and the result dtypes are NumPy's. NumPy is the
reference: every operation is checked against it, value by value, in every dtype. You can
hand NumPy arrays to PyCauset and get NumPy arrays back:

```python
a = np.asarray(A)                  # one copy into NumPy
print(type(a).__name__, a.dtype)   # ndarray float64
print(A + np.eye(2))               # an ndarray is an operand like any other
# [[5. 1.]
#  [2. 4.]]
```

A few differences are deliberate. The one you meet first: integer arithmetic never wraps. An
`int8` result that needs more room widens, where NumPy would overflow silently.

```python
k = pc.vector(np.array([100, 1], dtype=np.int8))
print(repr(k + k))    # DenseVector([200,   2], dtype=int16)
```

The full list is in [[guides/Differences from NumPy|Differences from NumPy]].

## 2. Structure is the class

A PyCauset matrix knows its shape beyond rows and columns. A diagonal matrix stores its
diagonal, a symmetric one stores one triangle, and an operation keeps the structure whenever
its result has it:

```python
D = pc.diag([1.0, 2.0, 3.0])
print(type(D @ D).__name__, pc.det(D))     # DiagonalMatrix 6.0

S = pc.symmetric(np.array([ [2.0, 1.0], [1.0, 2.0] ]))
print(type(S + S).__name__)                # SymmetricMatrix
print(pc.eigvalsh(S))                      # [1. 3.]
```

The causal matrix of a causal set is the case this matters most for. Sprinkle 2,000 points
into a 4-dimensional Minkowski diamond and the causal order is a strictly upper triangular
matrix of bits, one bit for each pair, so 250 kB instead of NumPy's 4 MB of `bool` or 32 MB
of float64:

```python
c = pc.causet(n=2000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
C = c.C
print(type(C).__name__, C.dtype, C.shape)   # TriangularMatrix bool (2000, 2000)

print(int(pc.sum(C)))                       # 184036 related pairs
print(round(c.myrheim_meyer_dimension(), 2))  # 4.1: the dimension, read off the order alone
print(len(c.longest_chain()))               # 13: the height of the order
```

`C @ C` counts paths: entry `(i, j)` is the number of elements between `i` and `j`. The
result is triangular too, in the smallest integer dtype that holds the counts.

```python
paths = C @ C
print(type(paths).__name__, paths.dtype)    # TriangularMatrix int16
```

## 3. Lazy where it pays

Some results are recipes until a value is needed. A product returns at once and is computed
by the first thing that reads it; `C + C.T` is never written out at all, it is read from
`C`'s bits.

```python
R = C + C.T
print(type(R).__name__, R.dtype, R.is_lazy)  # SymmetricMatrix int8 True

B = pc.matrix(np.random.default_rng(0).standard_normal((1000, 1000)))
P = B @ B                 # returns in microseconds
print(P.is_lazy)          # True: nothing computed yet

y = P @ pc.ones(1000)     # B @ (B @ ones): two matrix-vector products
print(P.is_lazy)          # True: P was never needed

print(round(P[0, 0], 6))  # -27.847363: the first read computes the whole product
print(P.is_lazy)          # False
```

The work you asked for still happens, it just happens later: when you print, save, export or
index the result. A script that seems to spend all its time in `pc.save` is usually computing
a product it asked for earlier. [[guides/Lazy Evaluation|Lazy Evaluation]] covers what is
lazy, what is not, and how to time code fairly.

## 4. Bigger than RAM is normal

Every matrix lives either in RAM or in a memory-mapped file. Small ones go to RAM, those above
the memory threshold (1 GiB by default) go to a file in the backing directory, and operations
do not care which. Here the threshold is lowered to 1 MB so a small matrix goes to a file:

```python
import os
import tempfile

with tempfile.TemporaryDirectory() as d:
    pc.set_backing_dir(d)
    pc.set_memory_threshold(1024**2)          # objects above 1 MB go to files

    Z = pc.zeros((1000, 1000))                # 8 MB of float64
    print(Z.backing_file.endswith(".pycauset-tmp"))   # True: a temporary file
    print(pc.sum(Z + 1))                      # 1000000.0, computed from the file

    pc.save(c, os.path.join(d, "diamond.pycauset"))   # the causal set: bits, seed, spacetime
    c2 = pc.load(os.path.join(d, "diamond.pycauset"))
    print(repr(c2))   # <CausalSet n=2000 spacetime=MinkowskiDiamond(dimension=4) seed=1>

    pc.set_memory_threshold(None)             # back to the default
    del Z, c2
```

`pc.load` maps the file and returns in milliseconds whatever its size; values are read when an
operation reaches them. That is how a causal set of 1,000,000 elements, a 62.5 GB causal
matrix, is sprinkled and analysed on a 32 GB machine (BENCHMARKS.md, "Bigger than RAM").

## 5. The spectrum of a causal set

The Pauli-Jordan matrix iΔ of a causal set is a complex Hermitian matrix built from its
causal order, and its spectrum is a standard object of the theory. PyCauset builds it as a
view over the bits and finds its largest eigenvalues by matrix-vector products, without ever
forming the dense n x n matrix:

```python
iD = c.pauli_jordan()
print(type(iD).__name__, iD.dtype, iD.is_lazy)   # AntiSymmetricMatrix complex_float64 True
w = pc.eigvalsh(iD, k=4)                          # the 4 of largest magnitude
print(np.round(np.asarray(w), 2))                 # [ 506.08 -506.08  286.54 -286.54]
```

The eigenvalues come in pairs `±λ`, as they must for `i` times a real antisymmetric matrix.
[[guides/Pauli-Jordan|The Pauli-Jordan Matrix]] explains the normalisation and runs it on
larger sets.

## Where next

- [[guides/User Guide|User Guide]]: how PyCauset thinks, in one read: objects, structure
  classes, dtypes, views, laziness and storage.
- [[guides/Causal Sets|Causal Sets]] and [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]:
  sprinkling and the order methods.
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]: solving, factorisations and
  eigenproblems.
- [[guides/Storage and Memory|Storage and Memory]]: RAM, files and the machine's memory.
- [[guides/howto/index|How-to recipes]]: short answers to "how do I ...".
- [[docs/index|API Reference]]: every function and class.
