Matrices are the backbone of PyCauset. The engine follows NumPy conventions, so it feels familiar.

`pycauset` behaves like NumPy at small scales (storing data in RAM), but keeps large matrices in memory-mapped files on disk (automatically, above a size threshold or when RAM is short).

# Creating a Matrix

Matrices can be created from data using **[[docs/functions/pycauset.matrix.md|pycauset.matrix]]**. Allocation is done via **[[docs/functions/pycauset.zeros.md|pycauset.zeros]]**, **[[docs/functions/pycauset.ones.md|pycauset.ones]]**, or **[[docs/functions/pycauset.empty.md|pycauset.empty]]**.

## Rectangular support (what is and isn’t NxM)

- **Dense numeric matrices are rectangular-aware**: for integer/float/complex dtypes you can allocate and operate on `(rows, cols)` shapes.
- **Dense boolean/bit matrices are rectangular-aware**: `dtype="bool"` / `dtype="bit"` maps to `DenseMatrix` (dtype `bool`) and supports `(rows, cols)` shapes.
- **Some matrix *types* are square-only by definition** (e.g. triangular/causal, diagonal, symmetric/antisymmetric). An identity matrix can be rectangular: `pc.identity((rows, cols))`.

`pycauset.matrix(...)` is a data constructor (aligned with `np.array(...)` semantics). It does not interpret integers/tuples as shapes. When you want to allocate by shape, use `zeros/ones/empty` with an explicit `dtype`.

`dtype` accepts multiple forms:
*   `pc` dtype tokens like `pc.int8`, `pc.int16`, `pc.int32`, `pc.int64`, `pc.uint32`, `pc.float16`, `pc.float32`, `pc.float64`, `pc.complex_float32`, `pc.bool_`
*   NumPy dtypes like `np.int16`, `np.float32`, `np.bool_`
*   Strings like `"int16"`, `"FLOAT32"` (case-insensitive)
*   Builtins like `int`, `float`, `bool`

Supported dtype strings (recommended):

- Bit/boolean: `"bit"`, `"bool"`, `"bool_"`
- Signed integers: `"int8"`, `"int16"`, `"int32"`, `"int64"`
- Unsigned integers: `"uint8"`, `"uint16"`, `"uint32"`, `"uint64"`
- Floats: `"float16"`, `"float32"`, `"float64"`
- Complex floats: `"complex_float16"`, `"complex_float32"`, `"complex_float64"`

Notes:

- `"int"` normalizes to `"int32"`; `"float"` normalizes to `"float64"`; `"uint"` normalizes to `"uint32"`.
- Complex is limited to complex floats (no `complex int*` / `complex bit`).

```python
import pycauset as pc
import numpy as np

# 1. From a list of lists (infers type)
M1 = pc.matrix(((1, 2), (3, 4)))  # Creates DenseMatrix (int32)

# 2. From a NumPy array
arr = np.random.rand(5, 5)
M2 = pc.matrix(arr)               # Creates DenseMatrix (float64)

# 3. Allocate by shape (dtype defaults to float64)
M3 = pc.zeros((100, 200), dtype=int)   # 100x200 DenseMatrix (int32) (zeros)
M4 = pc.zeros((100, 100), dtype=bool)  # 100x100 DenseMatrix (bool) (zeros)

# 4. Explicit int16 storage
M5 = pc.empty((100, 100), dtype=pc.int16)  # returns DenseMatrix (int16)

# 5. Unsigned integer storage
Mu = pc.empty((100, 100), dtype=pc.uint32)  # returns DenseMatrix (uint32)

# 6. Complex float storage (construct from data)
Mc = pc.matrix(((1 + 2j, 0), (0, 3 - 4j)), dtype=pc.complex_float32)  # DenseMatrix (complex_float32)

# 7. Causal Matrix (Specialized Triangular Bit Matrix)
# This is optimized for causal sets (strictly upper triangular)
C = pc.causal_matrix(100)
```

## Block matrices

> **Experimental in Release 1.** Block matrices work for construction, element access, `+ - *`,
> `@`, transposes, slicing and save / load, but they are not tested to the standard of
> the rest of the library: most linear algebra (`svd` included), reductions, element assignment
> and `copy` / `astype` are absent (comparisons work). Use a plain matrix for results you rely on.

### Goal

Represent a large matrix as a 2D grid of child matrices (blocks) without global densification; a grid has one dtype (the engine's promotion over its blocks; a float or complex grid casts its stored blocks to it when built), and block operations compute in it (for float and complex dtypes they agree with the same operations on the assembled matrix; integer results follow the engine's rule, below).

Integer results follow the engine's rule (DType System §5.1): they never wrap, and a block whose values need it evaluates in a wider dtype (int8 blocks of 100: `B + B` is int16, 200). A result's `dtype` is the one its operands' dtypes give until it is evaluated (an element read, `np.asarray`, `pc.save`), then the promotion of its blocks' dtypes, which may be wider (each block's integer dtype is sized by that block's values). An operation with a float32 grid takes such a result in the dtype it had when the operation was created: `(B @ B) + F` with a float32 `F` computes in float32 if `B @ B` was not evaluated yet, in float64 if it was and its blocks are int32 or wider.

### Minimal example

```python
import pycauset as pc

A = pc.matrix(((1.0, 0.0), (0.0, 1.0)))
B = pc.matrix(((2.0, 3.0), (4.0, 5.0)))

# 2x2 block grid of 2x2 blocks -> overall 4x4
BM = pc.matrix(((A, B), (B, A)))

assert BM.shape == (4, 4)
assert BM.block_rows == 2
assert BM.block_cols == 2

# Block access is explicit
blk00 = BM.get_block(0, 0)
assert blk00.shape == (2, 2)

# Element access reads through to the relevant block
_ = BM[0, 0]
```

### Construction rules (important)

For 2D nested sequences:

- If **every** element is matrix-like: constructs a block matrix.
- If **no** elements are matrices: constructs a dense native matrix (normal `pycauset.matrix` behavior).
- If you **mix** matrices and scalars: raises `TypeError` (ambiguous; no implicit lifting).
- NumPy arrays as elements raise `TypeError`: make each block a PyCauset matrix
  (`pc.matrix(a)`), or assemble one dense matrix with `np.block`.

Block-grid input rejects `dtype` and `**kwargs`.

A block may be empty (0 rows or 0 columns) if the grid as a whole has at least one row and one
column.

`get_block(r, c)` and `set_block(r, c, block)` take negative indices from the end; out of range
is `IndexError`.

A grid holds its blocks by reference, unlike the rule "views are values" for single matrices:
`get_block(0, 0)` is the matrix you passed, a write into it shows in the grid, in every slice of
the grid and in `copy.copy(BM)`, and a slice taken before a `set_block` keeps the old block.
`copy.copy(BM)` shares the grid itself (a `set_block` on one shows in the other); `copy.deepcopy`
and pickling give an independent grid.

### Operations, laziness, and slicing

- “Once block, always block”: `@`, `+`, `-`, `*`, `/` (with a matrix or a scalar), `-A`, `A.T`,
  `A.conj()` and `A.H` preserve block structure and return a block matrix result.
- Results are thunked per output block and evaluate only on triggers:
    - element access (`C[i, j]`),
    - dense conversion (`np.asarray(C)`),
    - persistence (`pc.save(C, ...)`),
    - another block operation reading a result block (`(L @ R) @ R` evaluates `L @ R`'s blocks
      as its leaves).
- Non-triggers: `repr/str`, shape/partition metadata, and `get_block`.
- Slicing: `A[r0:r1, c0:c1]` (step 1) returns the sub-grid without copying (the grid is refined
  at the slice bounds); `A[i, j]` reads one element (negative indices from the end).
- Partition mismatches during ops or slicing are handled by refinement (union of boundaries)
  with `SubmatrixView` tiles, computed as engine slices of their leaves (no silent densify).
- Staleness: thunks pin their inputs (a leaf's storage version, a grid's `set_block` count);
  writing a leaf or calling `set_block` makes them stale. Stale thunks raise on access (no
  auto-recompute).
- Comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`) give a bool block matrix, element by element.

### What a block matrix does not do

A block matrix offers only the operations above. Not offered (each raises):

- the linear algebra and reduction functions: `eigh`, `eig`, `eigvals`, `svd`, `svdvals`,
  `det`, `slogdet`, `inv`, `pinv`, `solve`, `lstsq`, `qr`, `lu`, `cholesky`, `cond`,
  `matrix_rank`, `trace`, `norm`, `sum`, `min`, `max`, `materialize` and the other functions
  that take one matrix raise `TypeError` ("does not take a BlockMatrix"): a block matrix is
  never densified behind your back. Convert it explicitly when it fits in memory:
  `pc.matrix(np.asarray(BM))`. `outer`, `cross` and `vecdot` take vectors and raise for it as
  for any matrix;
- element and slice assignment (`BM[i, j] = x`; replace a whole block with `set_block`);
- the methods of the engine's matrices: `copy`, `astype`, `sum`, `max`, `min`, `trace`,
  `fill`, `len(BM)`, iteration, `abs(BM)`, `BM ** k`, `&` / `|` / `^` / `~`, `BM[i]` and
  `BM[i, :]` (index both axes with slices: `BM[i:i + 1, :]`);
- vector operands (`BM @ v` raises `TypeError`; use an n x 1 matrix).

### Saving and loading

Saving a block matrix writes a container file plus a sidecar directory:

```python
pc.save(BM, "bm.pycauset")
# creates bm.pycauset and bm.pycauset.blocks.<token>/

BM2 = pc.load("bm.pycauset")
```

Saves evaluate thunk blocks **blockwise**, raise on stale thunks, and materialize `SubmatrixView` blocks locally for stable storage. See [[internals/Block Matrices.md|Block Matrices]] for the manifest shape and sidecar policy.


## Precision and Storage

Choose precision explicitly via `dtype` at allocation time:

```python
M16 = pc.empty((5000, 5000), dtype="float16")
M32 = pc.empty((5000, 5000), dtype="float32")
M64 = pc.empty((5000, 5000), dtype="float64")
```

# Matrix Operations

`pycauset` provides efficient implementations for matrix operations, mirroring `numpy` semantics where appropriate but optimized for specific matrix structures (e.g., triangular, bit-packed).

## Indexing, slicing, and assignment (NumPy-style)

PyCauset implements NumPy's indexing for matrices and vectors. A key indexes the rows when it is
not a tuple (`M[0]` is row 0, `M[1:]`, `M[ [0, 2] ]`), and iterating a matrix gives its rows.
Dense slices with step 1 are views (below). Every other selection is a copy:
- a principal window of a structured matrix (the same rows and columns, `T[2:5, 2:5]`,
  `S[::2, ::2]`) keeps its structure: a diagonal block of a triangular, symmetric,
  antisymmetric, Hermitian, diagonal or identity matrix is one, and of a causal matrix a causal
  matrix (the sub-causet). A lower (transposed) triangle's window is dense;
- other slices of structured matrices are dense copies in the source dtype, and read only the
  selected elements;
- `complex_float16` slices;
- vector slices.

Block matrices support element access and `bm[r0:r1, c0:c1]` sub-grids (no copy); see
"Block matrices" below.

### Basic indexing → views (shared until written)

* Supported: integers (negative wrap), `:`, `slice` with step (±), `...`.
* With both steps `1` the result is a view: it reads `M`'s storage, no copy.
* **Views are values (a difference from NumPy).** Writing into a view, or into `M` while a
  view of it exists, first gives the written object its own copy (copy-on-write): the write
  never shows through to the other. NumPy's basic slices and `.T` write through. The same
  rule protects loaded snapshot files and lazy results.

```python
M = pc.matrix([ [1, 2, 3], [4, 5, 6] ], dtype="float64")
sub = M[:, 1:]          # a view: no copy
assert sub[0, 0] == 2
sub[0, 0] = 20          # sub gets its own storage
assert M[0, 1] == 2 and sub[0, 0] == 20
```

### Advanced indexing → copies

* Supported per axis: 1D integer arrays (negative wrap), 0-d integer arrays (an integer) and
  1D boolean masks; a list on its own (`M[ [0, 2] ]`) selects rows, as in NumPy. Float index
  arrays, bool scalars and `None` raise `IndexError`.
* A 2-D boolean mask of the matrix's shape (a NumPy array, or a pycauset bool matrix such as
  `M > 5`) picks its `True` elements in row-major order: `M[M > 5]` is a vector, and
  `M[M > 5] = 0` writes them.
* Vectors take the same keys: `v[1:3]`, `v[::-1]`, `v[ [0, 2] ]`, `v[v > 2]`, `v[...]`.
* Any use of arrays (alone or mixed with basic) returns a copy with NumPy shape rules; two 1-D
  array axes must have equal length, or one of them length 1 (`IndexError` otherwise, as
  NumPy). Index arrays of two or more dimensions (`M[np.ix_(r, c)]`, `M[r[:, None], c]`) raise
  `IndexError`; select rows, then columns: `M[r][:, c]`.

```python
rows = np.array([0, 1], dtype=int)
cols = np.array([2, 1], dtype=int)
picked = M[rows, cols]   # elements (0, 2) and (1, 1): a 1-D vector, as in NumPy
row = M[0, :]            # 1-D (an integer index drops its axis)
```

### Assignment with broadcasting

* RHS may be a scalar, a list or tuple, a NumPy 0/1/2-D array, or a pycauset matrix or vector.
* NumPy broadcast rules apply: an integer index drops its axis, so `M[:, 0] = [1, 2]` fills a
  column; a shape mismatch raises `ValueError` and nothing is written.
* Python values convert as single-element assignment does (`int8 M[0, :] = 300` raises
  `OverflowError`); arrays cast as NumPy's `astype` (a complex array into a real matrix keeps
  the real part, with NumPy's `ComplexWarning`), in every class.
* A single element follows NumPy too: a Python int must fit the dtype (`uint8 M[0, 0] = -1`
  raises `OverflowError`) and a Python complex cannot go into a real matrix (`TypeError`), while a
  NumPy scalar or 0-d array is cast (`np.int64(-1)` stores 255; a complex one keeps its real part,
  with `ComplexWarning`). Vectors alike. As in NumPy, a NumPy scalar into a signed integer dtype
  must fit after truncation (`int8 M[0, 0] = np.int64(300)` raises `OverflowError`; a 0-d array
  stores 44), and `inf` / `nan` into an integer element raise `OverflowError` / `ValueError`.
* Every class broadcasts the right-hand side (`T[0:2, :] = np.zeros(4)`), pairs a length-1
  index array with the other (`T[ [0, 1], [3] ] = 0.0`), and checks an empty selection's
  right-hand side as NumPy does (`T[0:0, :] = np.zeros(3)` raises `ValueError`).
* Casting RHS arrays triggers `PyCausetDTypeWarning`; narrowing or float→int casts also trigger `PyCausetOverflowRiskWarning`.
* A symmetric-family matrix (symmetric, antisymmetric, Hermitian, skew-Hermitian) stores one
  value per pair: a block write sets its elements in row order, each also setting its mirror,
  so where the block holds both `(i, j)` and `(j, i)` the later one stays. `S[:, :] = [[1, 2],
  [3, 4]]` stores 3 on both sides, silently; `pc.symmetric` checks its input instead
  (`ValueError` for that array).

```python
rhs = np.arange(6).reshape(2, 3)
M[:2, :3] = rhs          # broadcasts OK

M[:, :2] = np.array([1.5, 2.5], dtype=np.float32)  # warns: cast float32 → float64
```

### In-place operators

`A += B` rebinds `A` to `A + B`. NumPy updates the array in place, so another name for the old
`A` sees the change; in PyCauset it does not. This follows "views are values" above: a write
never shows through to another object.

### Comparisons

`== != < <= > >=` are element-wise, as in NumPy: the result is a bool matrix (or vector) of the
broadcast shape, for any dtypes, structures and views, against another matrix, a NumPy array, or
a scalar. Where a comparison of two zeros is False, a triangular or diagonal operand keeps its
structure: `(C @ C) > 0` (the pairs of a causal set joined by a 2-chain) is a bool triangle like
`C`, `D != 0` a bool diagonal; otherwise (`T == 0`, `T >= 0`) the result is dense. Integers compare exactly (signed with unsigned too), an integer with a float
in float64, complex numbers lexicographically (as NumPy, the real parts decide `<` / `>` only
when neither imaginary part is NaN: `(1 + nan j) < 2` is False), NaN unequal to everything. A Python float, int or complex takes a float32 / float16 / complex64 / complex_float16 operand's precision first, as NumPy 2's (`float32 [0.1] == 0.1` is True). As with NumPy arrays,
matrices are unhashable, and `bool(M)` is the value of a one-element matrix and a `ValueError`
otherwise, so `if A == B:` cannot pass silently. To test equality of whole matrices use
`pc.sum(A == B) == A.size`.

```python
A = pc.matrix([ [1, 2], [3, 4] ])
mask = A > 2             # [ [False, False], [True, True] ], dtype bool
assert pc.sum(mask) == 2
```

### Unsupported (current build)

* `None` / `newaxis` (matrices stay 2D-only).

See also: [[docs/classes/matrix/pycauset.MatrixBase.md|pycauset.MatrixBase]], [[project/protocols/NumPy Alignment Protocol.md|NumPy Alignment Protocol]], [[guides/Storage and Memory.md|Storage and Memory]]

## Matrix Multiplication (`matmul`)

Matrix multiplication is performed using [[docs/functions/pycauset.matmul.md|pycauset.matmul]](A, B). It follows the standard shape rule: `A.cols() == B.rows()` and returns a matrix of shape `(A.rows(), B.cols())`.

It supports every combination of matrix types. The result keeps the structure the product has by construction (two upper triangles give an upper triangle) and is dense otherwise.

| Operand A | Operand B | Result |
| :--- | :--- | :--- |
| dense | any | [[docs/classes/matrix/pycauset.DenseMatrix.md|pycauset.DenseMatrix]] |
| upper triangular | upper triangular | [[docs/classes/matrix/pycauset.TriangularMatrix.md|pycauset.TriangularMatrix]] |
| triangular | a transposed (lower) triangular | [[docs/classes/matrix/pycauset.DenseMatrix.md|pycauset.DenseMatrix]] |
| diagonal (or an identity of any shape) | any other class, either order | [[docs/classes/matrix/pycauset.DenseMatrix.md|pycauset.DenseMatrix]]: rows (columns) scaled, O(n^2) |
| `int32` dense | `bool` triangular (a causal matrix), either order | [[docs/classes/matrix/pycauset.DenseMatrix.md|pycauset.DenseMatrix]] (`int32`) |

The result's dtype follows the promotion rules of the operands' dtypes, not the classes:
float64 with complex128 is complex128, float64 with float32 is float32 (with a
`PyCausetDTypeWarning`; [[guides/Numpy Integration.md|NumPy Integration]] lists the differences from NumPy).

## Scalar Multiplication

Scalar multiplication is supported for all matrix types: `C = 0.5 * A`. When the result keeps
`A`'s dtype (a float matrix times a real number, an integer matrix times an integer that
fits) it is **lazily evaluated**:
-   The operation is $O(1)$ and does not iterate over data.
-   It updates an internal `scalar` field.
-   Values are multiplied on-the-fly when accessed or converted to numpy.

When the dtype changes (`0.5 * A` of an integer or bool matrix is float64) the result is
computed. The rules are in [[guides/Lazy Evaluation.md|Lazy Evaluation]].

## Vector-Matrix Multiplication

Use the `@` operator for matrix-vector multiplication.
-   **Matrix @ Vector**: `M @ v` returns a column vector ($M \times v$).
-   **Vector @ Matrix**: `v.T @ M` returns a row vector ($v^T \times M$).

# Linear Algebra

PyCauset includes a suite of linear algebra tools.

## Inversion

`pc.inv` works for every dtype, structure and view (integers invert to float64, as in NumPy); the matrix must be square.

```python
# Compute inverse
Inv = pc.inv(pc.matrix([ [4.0, 7.0], [2.0, 6.0] ]))
```


# Saving and Storing Matrices
In pycauset, large matrices are automatically stored on your device's storage disk to allow for work with humongous datasets. Small matrices may live in RAM for performance until they grow too large.

### Temporary Files & Lifecycle
By default, `pycauset` manages backing files automatically. Files are stored in a `.pycauset` directory in the current working directory.

*   **Configuration**: Call `pycauset.set_backing_dir("...")` once after import (and before allocating large matrices).
*   **Automatic Cleanup**: A temporary file is deleted when the last object using it goes (views share it). Leftovers of a crashed run are deleted at the next import, and the directory is swept again at exit.
*   **Manual Cleanup**: Call `matrix.close()` to release the storage now (its file goes once no other view uses it).

Temporary file types you may see in the backing directory:

*   `.pycauset-tmp`: session-only backing files holding payload bytes of file-backed objects.
*   `.part` (hidden, next to the saved file): the staging file of a `save()` in progress.

### Saving a Matrix
A matrix's backing file is temporary: it goes with the matrix. To permanently save a specific matrix, use [[pycauset.save]].


```python
# Save the matrix to a permanent location
pc.save(C, "my_saved_matrix.pycauset")
```

### Loading a Matrix
You can load any previously saved matrix file using [[pycauset.load]]. The function automatically detects the matrix type (Causal, Integer, Float, etc.) from the file header.

```python
# Load a matrix from disk
matrix = pc.load("my_saved_matrix.pycauset")

# Check the type
print(type(matrix).__name__, matrix.shape, matrix.dtype)
# TriangularMatrix (50, 50) bool (or DenseMatrix (50, 50) int32, etc.)
```

### Temporary Files
By default, `pycauset` manages backing files automatically. Files are stored in a `.pycauset` directory.
- **Automatic Cleanup**: A temporary file goes with the last object using it; leftovers are deleted on import and at exit.
- **Explicit Saving**: Use [[pycauset.save]] to keep specific matrices.

# Caching and Persistence

Whole-matrix results (determinant, trace, norms, eigenvalues, and, while at most 64 MiB, the
inverse, eigenvectors and factorizations) are cached on the matrix and saved with it: a loaded
matrix answers them without recomputing. They are restored only by the same PyCauset build and
only for the exact bytes they were computed from; any write to the matrix drops them. A scaled,
transposed or conjugated view of the same storage is answered from them where the quantity
follows (`det(2 * A)` from `det(A)`, `inv(A.T)` as a view of `inv(A)`; [[guides/Storage and Memory|Storage and Memory]]).


# Matrix Hierarchy

All matrix types derive from a shared C++ `MatrixBase` that owns the memory-mapped backing file and lifecycle management. The hierarchy is designed to support both dense and sparse/triangular structures efficiently.

```mermaid
classDiagram
    class MatrixBase {
        +uint64_t rows()
        +uint64_t cols()
        +uint64_t size()
        +complex scalar_
        +get(i, j)
    }
    class DenseMatrix~T~ {
        +read(i, j) T
    }
    class TriangularMatrix~T~ {
        +vector~uint64_t~ row_offsets_
        +read(i, j) T
    }
    
    MatrixBase <|-- DenseMatrix
    MatrixBase <|-- TriangularMatrix
```

### Common Types
| Python Class | C++ Implementation | Description |
| :--- | :--- | :--- |
| `DenseMatrix` (dtype `int32`) | `DenseMatrix<int32_t>` | Dense matrix of 32-bit integers. |
| `DenseMatrix` (dtype `float64`) | `DenseMatrix<double>` | Dense matrix of 64-bit floats. |
| `DenseMatrix` (dtype `bool`) | `DenseMatrix<bool>` | Dense matrix of booleans (bit-packed). |
| `TriangularMatrix` (dtype `bool`) | `TriangularMatrix<bool>` | Strictly upper triangular boolean matrix (Causal Matrix). |
| `TriangularMatrix` (dtype `float64`) | `TriangularMatrix<double>` | Strictly upper triangular float matrix. |

For working with causal matrices (a backbone of the causal set theory), `TriangularMatrix` (dtype `bool`) is the primary boolean specialization. Use `pycauset.causal_matrix(...)` to create one. `DenseMatrix` (dtype `int32`) stores 32-bit counts (e.g., from matrix multiplication). `TriangularMatrix` (dtype `float64`) and `DenseMatrix` (dtype `float64`) (dense) provide floating-point storage for analytical results.

# Performance & Parallelism

PyCauset uses multiple CPU cores for every operation large enough to gain from it.

## Automatic Parallelization

The library automatically detects the number of available CPU cores and parallelizes computationally intensive operations. No user configuration is required, but manual control is available.

*   **Inversion and solves**: a blocked LU factorization and triangular solves.
*   **Eigenvalues**: LAPACK through OpenBLAS (`eigvals`: `geev`; `eigh` / `eigvalsh`: `heevd`).
*   **Matrix Multiplication**: OpenBLAS `gemm` for dense numeric matrices, parallel bit kernels for causal matrices.
*   **Skew-symmetric spectra**: the full spectrum (`eigvals_skew`) through the dense Hermitian solver; the top k eigenvalues (`eigvals_arnoldi`) by a Krylov method whose products run on the causal bits.

### Controlling Thread Count

You can manually set the number of threads used by the library. This is useful for benchmarking or resource management.

```python
import pycauset
import os

# Use all available cores (default)
pycauset.set_num_threads(os.cpu_count())

# Limit to 4 threads
pycauset.set_num_threads(4)

# Check current setting
print(pycauset.get_num_threads())
```

## Performance Expectations

Performance depends heavily on CPU, memory bandwidth, storage speed, and dtype. Use the scripts in the repository's [`benchmarks/`](https://github.com/BrorH/pycauset/tree/main/benchmarks) folder (a source checkout; they are not in the pip package) to measure performance on your target machine.

## See also

- [[docs/functions/pycauset.matrix.md|pycauset.matrix]]
- [[docs/functions/pycauset.zeros.md|pycauset.zeros]]
- [[docs/functions/pycauset.empty.md|pycauset.empty]]
- [[docs/functions/pycauset.matmul.md|pycauset.matmul]]
- [[docs/classes/matrix/pycauset.MatrixBase.md|pycauset.MatrixBase]]
- [[internals/Memory and Data|internals/Memory and Data]]
- [[internals/DType System|internals/DType System]]
