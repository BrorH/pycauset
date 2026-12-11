# User Guide

How PyCauset thinks, in one read: what objects there are, how a matrix's class carries its
structure, how dtypes and views work, when work is done, and where data lives. Each section
is short and links to the guide that goes deeper. The code blocks run as one script, top to
bottom.

PyCauset is a linear-algebra engine written in C++ with NumPy's interface. It was built for
causal set theory, where the central object is the n x n causal matrix and n ranges from a few
elements to millions. Four design choices let the same code work across that range:

1. **Structure is the class.** A matrix's Python class says what is stored. A causal matrix
   is a bit-packed strictly upper triangular matrix, not a dense array of zeros and ones.
2. **Bigger than RAM is normal.** A matrix lives in RAM or in a memory-mapped file, and every
   operation works on either.
3. **Lazy where it pays.** Products, scalings, transposes and some sums are views or recipes,
   computed when a value is needed.
4. **NumPy is the reference.** Same names, dtypes and results, checked cell by cell; the few
   deliberate differences are listed.

## The objects

```mermaid
flowchart TB
    MB[MatrixBase] --> DM[DenseMatrix]
    MB --> TM[TriangularMatrix]
    MB --> SM[SymmetricMatrix]
    MB --> AM[AntiSymmetricMatrix]
    MB --> HM[HermitianMatrix]
    MB --> SH[SkewHermitianMatrix]
    MB --> DG[DiagonalMatrix]
    MB --> IM[IdentityMatrix]
    VB[VectorBase] --> DV[DenseVector]
    VB --> UV[UnitVector]
    CS[CausalSet] -- ".C" --> TM
```

There are three kinds of object:

- **Matrices**, one class per structure, all subclasses of
  [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]].
- **Vectors**: [[docs/classes/vector/pycauset.DenseVector.md|DenseVector]], and
  [[docs/classes/vector/pycauset.UnitVector.md|UnitVector]] for a basis vector that stores
  nothing.
- **Causal sets**: [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]], which holds a
  causal matrix (`c.C`) and, for a sprinkled set, the spacetime and seed that made it.

Block matrices (a grid of matrices, made by `pc.matrix` from a grid) exist but are
experimental in this release ([[guides/Matrix Guide|Matrix Guide]]).

```python
import pycauset as pc
import numpy as np

A = pc.matrix([ [4.0, 1.0], [1.0, 3.0] ])        # from nested lists
B = pc.matrix(np.arange(6.0).reshape(2, 3))    # from NumPy: the dtype is kept
Z = pc.zeros((1000, 1000), dtype="float32")    # by shape
v = pc.vector([1.0, 2.0])
print(A.shape, A.dtype, type(A).__name__)      # (2, 2) float64 DenseMatrix
print(B.shape, Z.dtype, v.shape)               # (2, 3) float32 (2,)
```

## Structure is the class

You choose the structure when you make a matrix, with the constructor for it. PyCauset never
inspects values to guess one: `pc.matrix` of an upper triangular array is a `DenseMatrix`.

| class | stores | made by |
|---|---|---|
| `DenseMatrix` | every element, rows x cols | `pc.matrix`, `pc.zeros`, `pc.ones`, `pc.empty` |
| `TriangularMatrix` | the upper triangle (strict, or with the diagonal) | `pc.TriangularMatrix(n, dtype, has_diagonal)`, `pc.causal_matrix` |
| `TriangularMatrix` of dtype `bool` | one bit per pair above the diagonal: the causal matrix | `pc.causal_matrix`, `pc.causet(...).C` |
| `SymmetricMatrix` | one triangle with the diagonal | `pc.symmetric(data)`, `A + A.T` |
| `AntiSymmetricMatrix` | one strict triangle | `pc.antisymmetric(data)`, `A - A.T` |
| `HermitianMatrix` | one triangle, real diagonal | `pc.hermitian(data)` |
| `SkewHermitianMatrix` | one triangle, imaginary diagonal | `pc.SkewHermitianMatrix(n, dtype)` |
| `DiagonalMatrix` | n values | `pc.diag(values)` |
| `IdentityMatrix` | nothing but a scale factor | `pc.identity(n)`, `pc.I` |

An operation returns the structure its result has. Values and dtypes are NumPy's either way;
only the storage and the work shrink.

```python
D = pc.diag([1.0, 2.0, 3.0])
S = pc.symmetric(np.array([ [2.0, 1.0], [1.0, 2.0] ]))
T = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
T[0, 0], T[0, 2], T[1, 1], T[2, 2] = 1.0, 5.0, 2.0, 4.0

print(type(D @ D).__name__)          # DiagonalMatrix
print(type(S + S).__name__)          # SymmetricMatrix
print(type(S @ S).__name__)          # DenseMatrix (a product of symmetric matrices is not symmetric)
print(type(T @ T).__name__, pc.det(T))   # TriangularMatrix 8.0
print(type(A + A.T).__name__)        # SymmetricMatrix
print(type(pc.matrix(np.triu(np.ones((3, 3))))).__name__)   # DenseMatrix: no guessing
```

The class enforces its structure. Writing below the diagonal of a triangular matrix raises:

```python
try:
    T[2, 0] = 1.0
except ValueError as e:
    print("ValueError:", e)          # ValueError: Upper triangular
```

The causal matrix is where this pays most. A causal set of n elements needs n(n-1)/2 bits,
n²/16 bytes: 62.5 GB at n = 1,000,000, where a NumPy `bool` array would take 1 TB and a
float64 one 8 TB. Its products, sums and closures run on the packed 64-bit words.

```python
C = pc.causal_matrix(np.triu(np.ones((4, 4), dtype=bool), 1))   # a 4-element chain
print(C)
# [[0 1 1 1]
#  [0 0 1 1]
#  [0 0 0 1]
#  [0 0 0 0]]
print(C @ C)               # paths of two steps: the number of elements between i and j
# [[0 0 1 2]
#  [0 0 0 1]
#  [0 0 0 0]
#  [0 0 0 0]]
```

The [[guides/Matrix Guide|Matrix Guide]] has every class and what each operation returns for
it.

## Dtypes and their two tiers

Every matrix and vector has one dtype: `bool` (stored as bits), `int8` to `int64`, `uint8` to
`uint64`, `float16`, `float32`, `float64`, and the complex `complex_float16`,
`complex_float32` (NumPy's `complex64`) and `complex_float64` (`complex128`).

- The **fast tier** (`bool`, the signed integers, `float32`, `float64`, `complex_float32`,
  `complex_float64`) has kernels of its own, held to NumPy's speed.
- The **storage tier** (unsigned integers, `float16`, `complex_float16`) is stored, saved and
  exported as itself, and computed by converting to the nearest fast-tier dtype and back. The
  results are the same; only speed differs.

Promotion follows NumPy, with three deliberate exceptions that keep data small and exact:
integer results widen instead of wrapping, Python integers default to `int32`, and `float32`
with `float64` stays `float32` (with a warning).

```python
k = pc.matrix(np.array([ [100] ], dtype=np.int8))
print((k + k).dtype, (k * 3)[0, 0])          # int16 300: widened, not wrapped
print(pc.vector([1, 2, 3]).dtype)            # int32
print((pc.matrix(np.ones((2, 2), np.float32)) + 1).dtype)   # float32
```

[[guides/Value Bounds|Value Bounds]] explains how an integer result's dtype is chosen, and
[[guides/Differences from NumPy|Differences from NumPy]] lists every difference.

## Views

`A.T`, `A.H`, `A.conj()`, `k * A` and slices `A[i:j, k:l]` cost O(1): they share `A`'s
storage and record a flag, a factor or a window. Operations read views directly, so `A.T @ A`
copies nothing.

Unlike NumPy, a view never shares writes. Writing into `A` after taking `A.T` leaves the view
with the old values: the written object gets its own copy first. This is what keeps loaded
files and lazy results unchanged when you edit something else.

```python
M = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
Mt = M.T
M[0, 1] = 9.0
print(Mt)
# [[1. 3.]
#  [2. 4.]]
print(Mt.is_lazy, (2 * M).is_lazy)     # True True: a flag and a factor, nothing copied
```

## When work is done

Some results are recipes until a value is needed:

- `A @ B` of float or complex matrices, and `C @ C` of a causal matrix, return at once; the
  first read computes the product once. `(A @ B) @ v` is never formed: it is `A @ (B @ v)`.
- `C + C.T`, `C - C.T`, `0.5 * (C - C.T)` and the Pauli-Jordan matrix of a causal set are
  read from `C`'s bits every time, and never stored.
- A scaling, transpose or conjugation is a view (above).

```python
G = pc.matrix(np.random.default_rng(0).standard_normal((500, 500)))
P = G @ G
print(P.is_lazy)                # True: nothing computed yet
y = P @ pc.ones(500)            # G @ (G @ ones): two matrix-vector products
print(P.is_lazy, y.shape)       # True (500,): P is still not computed
Q = pc.materialize(P)           # compute it now
print(Q.is_lazy)                # False
```

(A product with fewer than 65,536 elements, 256 x 256, is computed at once: a recipe would save
nothing.)

This moves time around. A script that builds a large product and then saves it spends its
time in `pc.save`, because that is the first thing that needs the product's values. To time an
operation, time it together with the first read, or call `pc.materialize` on its result.
[[guides/Lazy Evaluation|Lazy Evaluation]] has the full list of what is lazy and what is not.

A few derived values (determinants, eigenvalues, inverses, extremes) are kept with the matrix
they were computed from, so asking twice costs one lookup, and they are dropped the moment the
matrix changes.

## Where data lives

Each matrix and vector is in RAM or in a memory-mapped file. The engine decides when the object
is made:

- up to the **memory threshold** (1 GiB by default, `pc.set_memory_threshold`) it goes to RAM,
  unless free RAM minus the **memory reserve** (`pc.set_memory_reserve`) cannot hold it;
- above that it goes to a temporary file in the **backing directory** (`.pycauset` in the
  working directory, or `pc.set_backing_dir`), deleted with the object.

Operations work the same on both. Long passes over a file stream through it, read ahead and
watch the machine's memory pressure, so a computation larger than RAM slows to the disk's
speed instead of freezing the machine.

```python
import os
import tempfile

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "A.pycauset")
    pc.save(2 * A, path)               # values, class, dtype and view state
    A2 = pc.load(path)                 # memory-mapped: O(1) whatever the size
    print(type(A2).__name__, A2[0, 0]) # DenseMatrix 8.0
    A2.close()
```

`pc.save` writes one `.pycauset` file holding the values, the class, the dtype, the view
(factor, transpose, conjugation) and the derived values computed so far; a causal set keeps its
spacetime and seed. `pc.load` maps it back; `verify=True` reads the whole payload once to
check its checksum. NumPy's `.npy` and `.npz` go through `pc.save_npy`, `pc.load_npy`,
`pc.save_npz`, `pc.load_npz` and `pc.convert_file`.

See [[guides/Storage and Memory|Storage and Memory]],
[[guides/Saving and Loading Data|Saving and Loading Data]] and
[[guides/The PyCauset File Format|The PyCauset File Format]].

## NumPy in and out

```python
a = np.asarray(A)              # one copy into NumPy
print(A + np.eye(2))           # an ndarray is an operand, on either side
# [[5. 1.]
#  [1. 4.]]
print(np.ones(2) @ A)          # [5. 4.]
```

No PyCauset operation calls NumPy to compute its result: NumPy is the reference the results
are tested against, not a backend. An export of a very large or file-backed matrix raises
`MemoryError` instead of exhausting RAM ([[guides/Numpy Integration|NumPy Integration]]).

## Long calls, threads and diagnostics

- **Progress.** A call that runs longer than 5 seconds draws a progress line on stderr: the
  operation, a bar, the time spent and the time left. `pc.set_progress(False)` turns it off.
- **Ctrl-C** stops a long call (a single LAPACK routine stops when it ends, with a notice at
  once).
- **Threads.** PyCauset's kernels and OpenBLAS share one budget, all the CPUs by default:
  `pc.set_num_threads(4)` caps both.
- **Diagnostics.** `pc.debug_mode = True` prints the top-level calls (`matmul`, `inv`,
  `solve`, `save`, `load`) with their operands and wall time to stderr, each line prefixed
  `[pycauset]`.
- **Warnings** are subclasses of `pc.PyCausetWarning`: `PyCausetDTypeWarning` (a dtype
  rule that differs from NumPy applied), `PyCausetOverflowRiskWarning`,
  `PyCausetPerformanceWarning` and `PyCausetStorageWarning`. Filter them with Python's
  `warnings` module like any other.

```python
previous = pc.get_num_threads()
pc.set_num_threads(2)
print(pc.get_num_threads())    # 2
pc.set_num_threads(previous)
```

[[guides/Performance Guide|Performance Guide]] and [[guides/Advanced Usage|Advanced Usage]]
cover tuning.

## See also

- [[guides/Quickstart|Quickstart]]: the same ideas as a ten-minute tour.
- [[guides/Matrix Guide|Matrix Guide]] and [[guides/Vector Guide|Vector Guide]].
- [[guides/Linear Algebra Operations|Linear Algebra Operations]].
- [[guides/Causal Sets|Causal Sets]]: sprinkling and the order methods.
- [[guides/howto/index|How-to recipes]].
- [[docs/index|API Reference]].
