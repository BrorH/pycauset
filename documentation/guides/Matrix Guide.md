# Matrix Guide

A PyCauset matrix is four things at once: a **shape**, a **dtype** (the element type, as in
NumPy), a **structure class** (which elements are stored at all) and a **storage** (RAM or a
memory-mapped file). The first two you know from NumPy. The third is where PyCauset differs: a
symmetric matrix is a `SymmetricMatrix` that stores half its elements, a causal matrix is a
bit-packed strictly upper triangle, and an identity matrix stores nothing. Operations know
this, and give back the smallest class the result can have.

This guide covers how to make matrices, which structure classes exist and what each operation
returns for them, the dtypes, and views: what `A.T`, `2 * A` and `A[:, 1:]` cost and when a copy
happens. Linear algebra has its own guide ([[guides/Linear Algebra Operations|Linear Algebra
Operations]]), and so does storage ([[guides/Storage and Memory|Storage and Memory]]).

```python
import pycauset as pc
import numpy as np

A = pc.matrix([ [4.0, 1.0], [1.0, 3.0] ])
print(type(A).__name__, A.shape, A.dtype)   # DenseMatrix (2, 2) float64
print(A.backing_file)                       # :memory:
```

`backing_file` is `":memory:"` for a matrix in RAM and a path for one in a file. Small matrices
live in RAM; a matrix above the memory threshold, or made when RAM is short, lives in a file
without any change to your code.

## Making a matrix

### From data, or by shape

[[docs/functions/pycauset.matrix.md|pycauset.matrix]] takes 2-D data (nested lists, a NumPy
array, another PyCauset matrix), as `np.array` does. Shapes go to
[[docs/functions/pycauset.zeros.md|zeros]], [[docs/functions/pycauset.ones.md|ones]] and
[[docs/functions/pycauset.empty.md|empty]], which take `dtype` as a keyword (float64 by
default, as in NumPy). [[docs/functions/pycauset.array.md|pycauset.array]] follows the data's
dimension: 1-D data gives a vector, 2-D data a matrix.

```python
M = pc.matrix([ [1, 2], [3, 4] ])
print(M.dtype)                              # int32 (Python ints: int32, NumPy uses int64)

X = pc.matrix(np.arange(6.0).reshape(2, 3))
print(X.shape, X.dtype)                     # (2, 3) float64

Z = pc.zeros((1000, 500), dtype="float32")
print(type(Z).__name__, Z.shape, Z.dtype)   # DenseMatrix (1000, 500) float32

B = pc.ones((3, 3), dtype=bool)
print(B.dtype)                              # bool (stored as bits)

print(pc.array([1, 2, 3]).shape, pc.array([ [1, 2, 3] ]).shape)   # (3,) (1, 3)
```

`pc.matrix(5)` is not a 5 x 5 matrix: integers and tuples are data, never shapes. `empty`
returns zeroed storage (NumPy leaves it undefined).

### With a structure

Every structure has a constructor that checks its input:

| constructor | gives | checks |
|---|---|---|
| [[docs/functions/pycauset.symmetric.md|pc.symmetric(a)]] | `SymmetricMatrix` | `a == a.T` (floats within `isclose` tolerance) |
| [[docs/functions/pycauset.antisymmetric.md|pc.antisymmetric(a)]] | `AntiSymmetricMatrix` | `a == -a.T`, zero diagonal |
| [[docs/functions/pycauset.hermitian.md|pc.hermitian(a)]] | `HermitianMatrix` (complex) | `a == a.conj().T`, real diagonal |
| [[docs/functions/pycauset.diag.md|pc.diag(v)]] | `DiagonalMatrix` | 1-D input |
| [[docs/functions/pycauset.identity.md|pc.identity(n)]] | `IdentityMatrix` | none; `(rows, cols)` for a rectangle |
| [[docs/functions/pycauset.causal_matrix.md|pc.causal_matrix(n or data)]] | `TriangularMatrix` of `bool` | 0 / 1 values above the diagonal |
| `pc.TriangularMatrix(n, dtype, has_diagonal)` | `TriangularMatrix` | writes below the diagonal raise |

```python
rng = np.random.default_rng(0)
a = rng.standard_normal((4, 4))

S = pc.symmetric(a + a.T)
K = pc.antisymmetric(a - a.T)
H = pc.hermitian(a + a.T + 1j * (a - a.T))
D = pc.diag([1.0, 2.0, 3.0, 4.0])
I = pc.identity(4)
C = pc.causal_matrix(4, seed=2)
T = pc.TriangularMatrix(4, dtype="float64", has_diagonal=True)
T[:, :] = np.triu(a)                        # fill the stored part

for name, X in [("S", S), ("K", K), ("H", H), ("D", D), ("I", I), ("C", C), ("T", T)]:
    print(name, type(X).__name__, X.dtype)
# S SymmetricMatrix float64
# K AntiSymmetricMatrix float64
# H HermitianMatrix complex_float64
# D DiagonalMatrix float64
# I IdentityMatrix float64
# C TriangularMatrix bool
# T TriangularMatrix float64

print(C)
# [[0 0 0 1]
#  [0 0 1 0]
#  [0 0 0 1]
#  [0 0 0 0]]
```

`causal_matrix(n, seed=...)` fills each bit above the diagonal with probability 1/2. That is a
random bool triangle, not a partial order (above, 1 precedes 2 and 2 precedes 3, but 1 does not
precede 3). For a causal set, sprinkle one with `pc.causet(n)`
([[guides/Causal Sets|Causal Sets]]); its `.C` is the causal matrix of a real order.

**Structure is the class, never a guess.** PyCauset does not look at your values to find a
structure: `pc.matrix(np.triu(a))` is a `DenseMatrix` that happens to have zeros below the
diagonal. You say what the matrix is by choosing its constructor, and the class then holds you
to it:

```python
N = pc.matrix(np.triu(a))
print(type(N).__name__)                     # DenseMatrix

try:
    T[3, 0] = 1.0                           # below the stored triangle
except ValueError:
    print("ValueError")                     # ValueError

try:
    pc.symmetric([ [1.0, 2.0], [3.0, 4.0] ])
except ValueError as e:
    print(e)    # symmetric() input is not symmetric: A != A.T (within tolerance)
```

## The structure classes

Every class derives from [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]] and takes
every dtype it can hold (the [[docs/classes/matrix/index.md|class index]] lists them).

| class | stores | bytes (float64, n x n) | typical use |
|---|---|---|---|
| [[docs/classes/matrix/pycauset.DenseMatrix.md|DenseMatrix]] | every element, any `rows x cols` | 8 n^2 | general data, results with no structure |
| [[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]] | the upper triangle, with or without the diagonal | 4 n^2 | causal matrices (bool), retarded propagators |
| [[docs/classes/matrix/pycauset.SymmetricMatrix.md|SymmetricMatrix]] | the upper triangle, `A == A.T` | 4 n^2 | covariance, Gram matrices, `A + A.T` |
| [[docs/classes/matrix/pycauset.AntiSymmetricMatrix.md|AntiSymmetricMatrix]] | the strict upper triangle, `A == -A.T` | 4 n^2 | `C - C.T`, the Pauli-Jordan function |
| [[docs/classes/matrix/pycauset.HermitianMatrix.md|HermitianMatrix]] | the upper triangle, `A == A.conj().T` (complex dtypes) | 8 n^2 (complex128) | quantum operators, `i (C - C.T)` |
| [[docs/classes/matrix/pycauset.SkewHermitianMatrix.md|SkewHermitianMatrix]] | the upper triangle, `A == -A.conj().T` (complex dtypes) | 8 n^2 (complex128) | generators of unitary evolution |
| [[docs/classes/matrix/pycauset.DiagonalMatrix.md|DiagonalMatrix]] | the diagonal | 8 n | scalings, eigenvalue matrices |
| [[docs/classes/matrix/pycauset.IdentityMatrix.md|IdentityMatrix]] | nothing (a factor at most) | 0 | `I`, `c * I`, shifts `A - c * I` |

A bool matrix stores 1 bit per element, so a causal matrix of n elements takes n^2 / 16 bytes:
1/128 of NumPy's float64 array, 1/16 of NumPy's bool array. At n = 10^6 that is 62.5 GB, where a
dense float64 array would be 8 TB. The figure shows one 2048 x 2048 matrix in each class,
measured as the size of its saved file:

![Bytes per structure class for a 2048 x 2048 matrix, from 4.5 kB for an identity to 67 MB for a dense complex128 matrix; a causal matrix takes 0.27 MB against NumPy's 4.2 MB bool array and 33.6 MB float64 array](../docs/assets/figures/structure_memory.png)

(`tools/figures/structure_memory.py` draws it.)

A complex `SymmetricMatrix` (`A == A.T`) and a `HermitianMatrix` (`A == A.conj().T`) are
different structures, and so are their solvers. A combination that does not exist (an unsigned
`AntiSymmetricMatrix`, a real `HermitianMatrix`) raises `ValueError` saying why.

### Choosing a class

```mermaid
flowchart TD
    q0{"Is the matrix a relation<br/>(0 / 1, above the diagonal)?"} -->|yes| c["causal_matrix: bool TriangularMatrix"]
    q0 -->|no| q1{"Only a diagonal?"}
    q1 -->|"yes, all equal"| i["identity(n), times a factor"]
    q1 -->|yes| d["diag(v): DiagonalMatrix"]
    q1 -->|no| q2{"Zero below the diagonal?"}
    q2 -->|yes| t["TriangularMatrix"]
    q2 -->|no| q3{"A == A.T or A == -A.T?"}
    q3 -->|"complex, A == A.conj().T"| h["hermitian / SkewHermitianMatrix"]
    q3 -->|yes| s["symmetric / antisymmetric"]
    q3 -->|no| n["DenseMatrix"]
```

Picking the right class pays twice. Memory: half for the triangle families, n instead of n^2
for a diagonal. Speed: some routines use the class (`solve` with a `TriangularMatrix` is one triangular
solve, no LU; `det` of a triangle is the product of its diagonal, and its `eigvals` are read off
the diagonal).

## What an operation returns

An operation keeps the structure the result has by construction and is dense otherwise. Symmetric
plus symmetric is symmetric, triangle times triangle is a triangle, a diagonal scales a triangle
into a triangle; symmetric times symmetric is in general not symmetric, so it is dense.

```python
print(type(S + S).__name__, type(S @ S).__name__, type(2 * S).__name__)
# SymmetricMatrix DenseMatrix SymmetricMatrix
print(type(T @ T).__name__, type(D @ T).__name__, type(T + D).__name__)
# TriangularMatrix TriangularMatrix TriangularMatrix
print(type(T + T.T).__name__, type(S * K).__name__, type(K * K).__name__)
# SymmetricMatrix AntiSymmetricMatrix SymmetricMatrix
print(type(I @ S).__name__, type(I + I).__name__)
# SymmetricMatrix IdentityMatrix
print((C @ C).dtype, type(C @ C).__name__)
# int8 TriangularMatrix   (path counts, in the smallest integer type that holds n - 2)
```

The full tables, for float64 operands of each class (rows: the left operand; `Tri` is an upper
triangle):

**`A + B`** (and `A - B`)

| | Dense | Tri | Sym | Anti | Diag | Ident |
|---|---|---|---|---|---|---|
| **Dense** | Dense | Dense | Dense | Dense | Dense | Dense |
| **Tri** | Dense | Tri | Dense | Dense | Tri | Tri |
| **Sym** | Dense | Dense | Sym | Dense | Sym | Sym |
| **Anti** | Dense | Dense | Dense | Anti | Dense | Dense |
| **Diag** | Dense | Tri | Sym | Dense | Diag | Diag |
| **Ident** | Dense | Tri | Sym | Dense | Diag | Ident |

**`A * B`** (element-wise: a zero in either operand is a zero of the result)

| | Dense | Tri | Sym | Anti | Diag | Ident |
|---|---|---|---|---|---|---|
| **Dense** | Dense | Tri | Dense | Dense | Diag | Diag |
| **Tri** | Tri | Tri | Tri | Tri | Diag | Diag |
| **Sym** | Dense | Tri | Sym | Anti | Diag | Diag |
| **Anti** | Dense | Tri | Anti | Sym | Diag | Diag |
| **Diag** | Diag | Diag | Diag | Diag | Diag | Diag |
| **Ident** | Diag | Diag | Diag | Diag | Diag | Ident |

**`A @ B`**

| | Dense | Tri | Sym | Anti | Diag | Ident |
|---|---|---|---|---|---|---|
| **Dense** | Dense | Dense | Dense | Dense | Dense | Dense |
| **Tri** | Dense | Tri | Dense | Dense | Tri | Tri |
| **Sym** | Dense | Dense | Dense | Dense | Dense | Sym |
| **Anti** | Dense | Dense | Dense | Dense | Dense | Anti |
| **Diag** | Dense | Tri | Dense | Dense | Diag | Diag |
| **Ident** | Dense | Tri | Sym | Anti | Diag | Ident |

A few rules the tables do not show:

* An upper triangle with a lower one (`T + T.T`, `T @ T.T`) is dense, except `A + A.T` and
  `A - A.T` of one matrix, which are `SymmetricMatrix` and `AntiSymmetricMatrix` (half the
  memory). Two lower triangles (`T.T + T.T`) give a lower triangle: a `TriangularMatrix` viewed
  transposed.
* `/` gives a dense result (0 / 0 is `nan`, so the empty part is not zero).
* A scalar keeps the class: `2 * S` is symmetric, `3 * I` an identity with the factor 3.
* `inv` and the decompositions return dense matrices (`inv` of a symmetric matrix, the factors
  of `cholesky`, `lu` and `qr`); each function page says what it returns.
* The class pages list the element-wise rules in full, for example
  [[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]].

Values and dtypes do not depend on the class: `S @ S` has the values and dtype of the same
product of two dense matrices. A structured result differs from NumPy in one place: a structural
zero (the empty part of a triangle, the off-diagonal of a diagonal matrix) stays 0 against `inf`
or `nan`, where NumPy's `0 * inf` is `nan` ([[guides/Differences from NumPy|Differences from
NumPy]]).

## dtypes

Fifteen dtypes, each in every structure that can hold it:

| kind | dtypes | bytes per element |
|---|---|---|
| bool | `bool` (also spelled `bit`, `bool_`) | 1/8 in `DenseMatrix`, `TriangularMatrix` and vectors; 1 in the other classes |
| signed integer | `int8`, `int16`, `int32`, `int64` | 1, 2, 4, 8 |
| unsigned integer | `uint8`, `uint16`, `uint32`, `uint64` | 1, 2, 4, 8 |
| float | `float16`, `float32`, `float64` | 2, 4, 8 |
| complex | `complex_float16`, `complex_float32` (`complex64`), `complex_float64` (`complex128`) | 4, 8, 16 |

`dtype=` takes any spelling of them: a string (any case), a NumPy dtype, a Python type, or the
module's tokens (`pc.float32`, `pc.int8`, ...). `A.dtype` is PyCauset's name for it, a string
that compares equal to every spelling (`A.dtype == np.float64` is True).

```python
for spelling in ["float32", np.float32, pc.float32, "FLOAT32", "complex64", "bit", int, float]:
    print(repr(spelling), pc.zeros(2, dtype=spelling).dtype)
# 'float32' float32
# <class 'numpy.float32'> float32
# 'float32' float32
# 'FLOAT32' float32
# 'complex64' complex_float32
# 'bit' bool
# <class 'int'> int32
# <class 'float'> float64
```

**Defaults.** Data without a dtype of its own gets one as NumPy would give it, with one change:
Python integers are `int32`, not `int64` (half the memory, values up to 2^31 - 1; a larger value
widens). A NumPy array keeps its dtype. [[docs/functions/pycauset.asarray.md|pc.asarray]], and
the functions that accept lists as operands, import a list as NumPy does, so its integers are
`int64`:

```python
print(pc.matrix([ [1, 2] ]).dtype, pc.matrix(np.array([ [1, 2] ])).dtype, pc.asarray([ [1, 2] ]).dtype)
# int32 int64 int64
```

**Promotion** follows NumPy's tables, with three deliberate changes:

* integer arithmetic never wraps: the result widens when its values need it, so its dtype can
  depend on the values ([[guides/Value Bounds|Value Bounds]]);
* `float32` with `float64` stays `float32` (and `complex64` with `float64` is `complex64`), with
  a `PyCausetDTypeWarning` saying so: small dtypes stay small;
* integer division of two 8- or 16-bit integers gives `float32`, which holds both exactly.

```python
import warnings

x32 = pc.matrix(np.ones((2, 2), dtype=np.float32))
x64 = pc.matrix(np.ones((2, 2)))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    print((x32 + x64).dtype, w[0].category.__name__)   # float32 PyCausetDTypeWarning
```

The complete list is in [[guides/Differences from NumPy|Differences from NumPy]], the rules in
[[internals/DType System|DType System]].

### The two tiers

Every dtype is stored, read, saved, exported and accepted by every operation. They differ in
how operations compute:

* **Fast tier**: `bool`, `int8` to `int64`, `float32`, `float64`, `complex64`, `complex128`.
  These have kernels of their own, held to NumPy's speed.
* **Storage tier**: `uint8` to `uint64`, `float16`, `complex_float16`. An operation converts the
  operand to a fast-tier dtype (`uint8` to `int16`, `uint16` to `int32`, `uint32` and `uint64`
  to `int64`, `float16` to `float32`, `complex_float16` to `complex64`), computes there and
  converts the result back. Values and result dtypes are the same as if a kernel of their own
  had run; only speed differs, by the extra passes.

```python
h = pc.matrix(np.ones((2, 2), dtype=np.float16))
print((h + h).dtype)                                        # float16
print(np.asarray(pc.zeros(2, dtype="complex_float16")).dtype)   # complex64 (NumPy has no complex32)
```

On a 10-core Windows PC, `A + A` of a 2000 x 2000 matrix took about 1.3 ms in `int16` and 3
ms in `uint16`. Use the storage tier for data you keep (a `uint8` image, a `float16` archive);
compute in the fast tier.

Half precision with a wider float widens, as in NumPy (`float16 + float64` is `float64`): three
digits are too few to keep silently. Linear algebra computes single-precision input in single
precision (NumPy computes in double and rounds), which is faster and less accurate; convert with
`A.astype("float64")` when you need NumPy's digits.

## Views: transposes, conjugates, factors and slices

Some operations return a **view**: an object that reads another's storage, with a flag or a
factor saying how. A view costs O(1) time and no memory, and it behaves as an ordinary matrix of
its class and dtype.

| expression | view | flag |
|---|---|---|
| `A.T`, `A.transpose()` | transposed | `A.T.is_transposed()` |
| `A.conj()`, `A.H` | conjugated (and transposed) | `is_conjugated()` |
| `k * A`, `A * k`, `-A` (the dtype unchanged), `A / k` for a power of two | a factor | `A.scalar` |
| `A[i:j, k:l]` of a dense matrix (step 1) | a window | none: its elements are the stored ones |

`A.is_lazy` is True when the elements are computed on read (a factor, a transpose, a
conjugation, a lazy product); a dense window is read in place, so its `is_lazy` is False.

```python
A = pc.matrix([ [1.0, 2.0, 3.0], [4.0, 5.0, 6.0] ])

At = A.T
print(At.shape, At.is_transposed(), At.is_lazy)   # (3, 2) True True

B = 2.5 * A
print(B.scalar, B.is_lazy)                        # (2.5+0j) True
print(B)
# [[ 2.5  5.   7.5]
#  [10.  12.5 15. ]]

W = A[:, 1:]
print(W.shape, W.is_lazy)                         # (2, 2) False

Zc = pc.matrix([ [1 + 2j, 3j] ])
print(Zc.conj(), Zc.H.shape)                      # [ [1.-2.j 0.-3.j] ] (2, 1)

print((2 * (3 * A)).scalar)                       # (6+0j): factors fold into one
```

`A.scalar` is always a complex number (a real factor has imaginary part 0).

### Views are values

Writing into a view, or into a matrix that has views, never shows through to the other object.
The written one first takes its own copy of the storage (copy-on-write). NumPy differs here: its
basic slices and `.T` share writes.

```python
W[0, 0] = 20.0
print(A[0, 1], W[0, 0])     # 2.0 20.0   (A unchanged)

A[1, 2] = -6.0
print(At[2, 1])             # 6.0        (the transpose taken earlier keeps the old value)
```

The same rule protects a loaded file (writing into a memory-mapped matrix never changes the file
you loaded it from) and lazy results. `A += B` rebinds `A` to `A + B`; another name for the old
`A` keeps the old values.

### When a copy happens

Everything that is not in the view table above is a new matrix with its own storage:

* a dense slice with a step other than 1 (`A[::2, :]`), an index array or a mask (`A[[0, 1], :]`,
  `A[A > 0]`);
* a slice of a structured matrix. A principal window (the same rows and columns, `T[1:4, 1:4]`)
  keeps the class: a window of a triangle is a triangle, of a causal matrix the causal matrix of
  the sub-causet; other windows are dense;
* a factor that changes the dtype: `2.5 * M` of an integer matrix is a computed float64 matrix
  (a causal matrix is the exception: `0.5 * C` stays a view over its bits);
* `A.copy()`, `A.astype(dtype)`, and [[docs/functions/pycauset.materialize.md|pc.materialize(A)]],
  which writes a view or a lazy result out into storage of its own.

```python
print(A[::2, :].is_lazy, A[[0, 1], :].is_lazy)   # False False (copies)
print((2.5 * pc.matrix([ [1, 2] ])).is_lazy)       # False (int32 to float64: computed)

P = pc.materialize(B)
print(P.is_lazy, P[1, 1])                        # False 12.5

T5 = pc.TriangularMatrix(5, dtype="float64", has_diagonal=True)
print(type(T5[1:4, 1:4]).__name__, type(T5[0:2, 2:5]).__name__)   # TriangularMatrix DenseMatrix
C6 = pc.causal_matrix(6, seed=3)
print(type(C6[2:5, 2:5]).__name__, C6[2:5, 2:5].dtype)            # TriangularMatrix bool
```

You rarely need `materialize`. Operations read views directly, at the speed of the stored
matrix; it pays before many single-element reads of a lazy result, or to fix the time a lazy
product is computed ([[guides/Lazy Evaluation|Lazy Evaluation]]).

## Indexing and assignment

PyCauset implements NumPy's indexing for every class. A key that is not a tuple indexes rows
(`M[0]` is row 0, `M[1:]`, `M[ [0, 2] ]`), and iterating a matrix gives its rows.

* **Basic keys**: integers (negative from the end), slices with any step, `...`. An integer drops
  its axis: `M[0, :]` is a vector.
* **Index arrays and masks**: 1-D integer arrays and 1-D boolean masks per axis, as in NumPy; two
  1-D index arrays pick elements pairwise (`M[rows, cols]`). A 2-D boolean mask of the matrix's
  shape (`M[M > 5]`) gives the selected elements as a vector, in row-major order. Index arrays
  of two or more dimensions (`M[np.ix_(r, c)]`) raise `IndexError`: write `M[r][:, c]`.
* `None` / `np.newaxis` raise `IndexError`: matrices stay 2-D.

```python
M = pc.matrix([ [1.0, 2.0, 3.0], [4.0, 5.0, 6.0] ])
print(M[1])                          # [4. 5. 6.]
print(M[:, ::-1])
# [[3. 2. 1.]
#  [6. 5. 4.]]
print(M[np.array([0, 1]), np.array([2, 1])])   # [3. 5.]
print(M[M > 2.5])                    # [3. 4. 5. 6.]
```

Assignment takes a scalar, a list, a NumPy array or a PyCauset object on the right, with NumPy's
broadcasting; a shape mismatch raises `ValueError` and writes nothing.

```python
M[:, 0] = [10.0, 40.0]               # fills a column
M[M > 5] = 0.0                       # masked write
print(M)
# [[0. 2. 3.]
#  [0. 5. 0.]]
```

The rules for values that do not fit:

* A Python int must fit the dtype (`int8 M[0, 0] = 300` raises `OverflowError`); a Python
  complex cannot go into a real matrix (`TypeError`); `inf` and `nan` into an integer raise.
* A NumPy array is cast as NumPy's `astype` casts it, with a `PyCausetDTypeWarning` (and a
  `PyCausetOverflowRiskWarning` for narrowing or float-to-integer casts).
* A structured matrix refuses a non-zero value outside its stored part (`ValueError`). A
  symmetric-family matrix stores one value per pair: a block write sets each element and its
  mirror, so where the block holds both `(i, j)` and `(j, i)` the later one in row order stays.
  `pc.symmetric` checks its input instead.

## Comparisons

`== != < <= > >=` are element-wise and give a bool matrix of the broadcast shape, for any dtypes,
classes and views, against a matrix, a NumPy array or a scalar. Where a comparison of two zeros
is False, a triangular or diagonal operand keeps its class: `(C @ C) > 0` (the pairs joined by a
2-chain) is a bool triangle like `C`.

```python
E = pc.matrix([ [1, 2], [3, 4] ])
mask = E > 2
print(mask.dtype, pc.sum(mask))      # bool 2
print(type((C @ C) > 0).__name__)    # TriangularMatrix
```

Integers compare exactly (signed with unsigned too), an integer with a float in float64,
complex numbers lexicographically as in NumPy, and NaN is unequal to everything. As with NumPy
arrays, `bool(M)` of more than one element raises `ValueError`, so `if A == B:` cannot pass
silently; test whole matrices with `pc.sum(A == B) == A.size`.

## Products with vectors

`M @ v` of a matrix and a 1-D vector is a 1-D vector, as in NumPy; `v @ M` too, and `v.T @ M` is
a `(1, n)` row. The [[guides/Vector Guide|Vector Guide]] has the details.

## Block matrices (experimental)

!!! warning "Experimental in Release 1"
    Block matrices work for construction, element access, `+ - * /`, `@`, transposes, slicing,
    comparisons and save / load. They are not tested to the standard of the rest of the
    library, and most linear algebra is absent. Use a plain matrix for results you rely on.

`pc.matrix` of a 2-D grid whose elements are all matrices gives a `BlockMatrix`: a large matrix
held as a grid of child matrices, never densified behind your back. Block rows share a height,
block columns a width.

```python
P1 = pc.matrix([ [1.0, 0.0], [0.0, 1.0] ])
P2 = pc.matrix([ [2.0, 3.0], [4.0, 5.0] ])
BM = pc.matrix([ [P1, P2], [P2, P1] ])
print(type(BM).__name__, BM.shape, BM.block_rows, BM.block_cols)   # BlockMatrix (4, 4) 2 2
print(BM[0, 2], BM.get_block(1, 0)[1, 1])                          # 2.0 5.0

R = BM @ BM                          # one thunk per output block, nothing computed yet
print(np.asarray(R)[0])              # [17. 21.  4.  6.]
```

* A grid mixing matrices and numbers, or holding NumPy arrays, raises `TypeError`.
* `@`, `+`, `-`, `*`, `/`, `-A`, `.T`, `.conj()` and `.H` return block matrices whose blocks are
  computed when read: an element access, `np.asarray`, `pc.save`, or another block operation
  that reads them. `repr`, the shape and `get_block` do not compute.
* `BM[r0:r1, c0:c1]` is a sub-grid without a copy; `BM[i, j]` reads one element.
* A grid holds its blocks by reference: a write into a block shows in the grid. `set_block(r, c,
  block)` replaces a block; a pending result that read the old block becomes stale and raises
  `StaleThunkError` when read.
* Integer blocks follow the no-wrap rule block by block, so a result's dtype is the one its
  operands give until it is evaluated, then the promotion of its blocks' dtypes (which may be
  wider).
* Not offered (each raises): the linear algebra and reduction functions (`eigh`, `svd`, `det`,
  `inv`, `solve`, `trace`, `norm`, `sum`, `materialize`, ...), element assignment, `copy`,
  `astype`, `len`, iteration, bitwise operators, and `BM @ v` with a vector (use an n x 1
  matrix). Assemble a block matrix that fits in memory with `pc.matrix(np.asarray(BM))`.

`pc.save` writes a block matrix as a container file plus a sidecar directory of its blocks,
evaluating pending blocks one at a time; `pc.load` reads it back
([[internals/Block Matrices|Block Matrices]]).

## Storage and derived values

Where a matrix lives (RAM or a memory-mapped file), how to set the threshold and the backing
directory, and how to save and load are covered in [[guides/Storage and Memory|Storage and
Memory]] and [[guides/Saving and Loading Data|Saving and Loading Data]].

Whole-matrix results (the determinant, the trace, norms, eigenvalues, and, up to 64 MiB, the
inverse, eigenvectors and factorizations) are kept with the matrix that produced them and saved
with it, so asking twice computes once, and a loaded matrix answers without recomputing. Any
write to the matrix drops them, so a kept value is never stale
([[internals/Memory and Data|Memory and Data]], "Derived values").

## See also

- [[guides/Vector Guide|Vector Guide]]
- [[guides/NxM Support|Rectangular matrices]]
- [[guides/Value Bounds|Value Bounds]]
- [[guides/Differences from NumPy|Differences from NumPy]]
- [[guides/Lazy Evaluation|Lazy Evaluation]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
- [[docs/classes/matrix/index.md|Matrix classes]]
- [[internals/DType System|DType System]]
