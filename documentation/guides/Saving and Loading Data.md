# Saving and Loading Data

`pc.save(obj, path)` writes a matrix, vector, block matrix or causal set to one `.pycauset`
file; `pc.load(path)` opens it again, of the same class, dtype and view. This page shows what a
file keeps, how laziness and saving meet, how to open files larger than RAM, and how to move data
to and from NumPy's `.npy` and `.npz`. What is inside the file is the subject of
[[guides/The PyCauset File Format|The PyCauset File Format]].

## Save and load

```python
import tempfile
import time
from pathlib import Path

import numpy as np
import pycauset as pc

tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
d = Path(tmp.name)

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
pc.save(A, d / "A.pycauset")

B = pc.load(d / "A.pycauset")
print(type(B).__name__, B.dtype, B.shape)   # DenseMatrix float64 (2, 2)
print(B)
# [[1. 2.]
#  [3. 4.]]
```

Missing directories on the way to `path` are created. The write is atomic: the new file is
written next to the target and renamed over it only once complete, so a crash leaves the old file
or the new one, never a mixture. Saving over a file you have loaded is safe; the loaded object
keeps reading the old file's data.

## What a file keeps

A file records everything that gives the values their meaning, so a load returns the object you
saved, not a dense array of numbers:

| Saved | Comes back as |
|---|---|
| the class (`SymmetricMatrix`, `TriangularMatrix`, `DiagonalMatrix`, `IdentityMatrix`, ...) | the same class, with the same packed storage |
| the dtype, `complex_float16` and `bool` included | the same dtype |
| a view's factor, transpose and conjugation (`2.5 * A.T`, `A.conj()`) | the same view, over the same stored values |
| a lazy closure such as `C - C.T`, a slice | its values, stored, of its class |
| a product not computed yet (`A @ B`) | its values: the save computes it |
| derived values computed so far (determinant, inverse, eigenvalues, norms, ...) | the same values, not recomputed |
| a causal set: its causal matrix, spacetime, size and seed | a `CausalSet`, with coordinates if it was sprinkled |

```python
S = pc.symmetric([ [2.0, 1.0], [1.0, 3.0] ])
pc.save(S, d / "S.pycauset")
print(type(pc.load(d / "S.pycauset")).__name__)   # SymmetricMatrix

V = 2.5 * pc.matrix([ [0.0, 1.0], [2.0, 3.0] ]).T  # a view: factor 2.5, transposed
pc.save(V, d / "V.pycauset")
W = pc.load(d / "V.pycauset")
print(W.scalar, W.is_transposed())                # (2.5+0j) True
print(W)
# [[0.  5. ]
#  [2.5 7.5]]

C = pc.causal_matrix(8, seed=3)
pc.save(C - C.T, d / "D.pycauset")               # a closure over C's bits
D = pc.load(d / "D.pycauset")
print(type(D).__name__, D.dtype, D.is_lazy)       # AntiSymmetricMatrix int8 False
```

A file never depends on another file: a view is saved as its source's values with the view's
factor and flags.

## Saving forces lazy work

Products, scalings and closures in PyCauset are lazy: `2 * (A @ A)` returns at once and computes
its values when something reads them ([[guides/Lazy Evaluation|Lazy Evaluation]]). A save reads
every value, so a save is often where the time of earlier lines is spent:

```python
A = pc.matrix(np.random.default_rng(0).standard_normal((1500, 1500)))

t0 = time.perf_counter()
B = 2 * (A @ A)                     # returns at once: the product is a recipe
t1 = time.perf_counter()
pc.save(B, d / "B.pycauset")        # computes A @ A, then writes it
t2 = time.perf_counter()
print(B.is_lazy, t2 - t1 > t1 - t0)  # True True
```

On a 10-core Windows PC the line `B = 2 * (A @ A)` takes under a millisecond and the save about
60 ms, most of it the product. A second save of `B` takes about 20 ms: the product, once computed,
is kept. The factor 2 stays a view (`B.is_lazy` stays True) and is saved as a factor, not
multiplied into the values. When you time a computation, time the save or call
`pc.materialize(B)` inside the timed region; otherwise the clock stops before the work starts.
For a long save, the progress line names the stage: `pycauset save: computing a lazy result`,
then `pycauset save: writing`.

## Causal sets

A causal set saves its causal matrix (one bit per pair) with its size, spacetime and seed.
A sprinkled set comes back with its coordinates, regenerated from the seed:

```python
c = pc.causet(200, seed=7)
c.save(d / "c.pycauset")                    # the same as pc.save(c, path)
c2 = pc.load(d / "c.pycauset")              # or pc.CausalSet.load(path)
print(repr(c2))     # <CausalSet n=200 spacetime=MinkowskiDiamond(dimension=2) seed=7>
print(pc.sum(c2.C) == pc.sum(c.C))          # True
print(c2.coordinates([0]).shape)            # (1, 2)
```

The file of `c` is 7,907 bytes: a 4,096-byte header, 3,296 bytes of bits (the 19,900 pairs, each
row padded to 64-bit words) and the metadata. A set of 30,000 elements is a 56 MB file.

The seed describes the order the set was sprinkled with. After a write into `c.C` the order is
no longer that sprinkle, so the file keeps the order alone: the loaded set has no seed and no
coordinates.

## Saved results come back

Some results are kept with the matrix that produced them until it changes: determinants, traces,
sums, norms, ranks and eigenvalues, and inverses, eigenvectors and factorizations up to
64 MiB each ([[guides/Lazy Evaluation|Lazy Evaluation]], the derived-value cache). `pc.save` writes them into
the file, and `pc.load` brings them back, so a determinant that took an hour is there again
after loading:

```python
A = pc.matrix(np.random.default_rng(1).standard_normal((300, 300)) / 10)
sign, logdet = pc.slogdet(A)        # computed: an LU of A
pc.inv(A)                           # computed and kept with A
pc.save(A, d / "A300.pycauset")

A2 = pc.load(d / "A300.pycauset")
before = pc.set_io_trace(True)
print(pc.slogdet(A2) == (sign, logdet))    # True
print(pc.last_io_trace("slogdet")["kernels"])  # []: no kernel ran, the saved value was used
pc.set_io_trace(before)
```

They come back only into the same PyCauset build that saved them (another version may compute in
another order), and only for the exact values they were computed from: the load compares the
payload with its checksum first (one read of it). A write into the loaded matrix discards them,
as it does for any matrix.

## Opening files larger than RAM

`pc.load` maps the file: no value is read until an operation needs it. Opening a 62.5 GB causal
matrix takes milliseconds, and an operation that reads a few rows reads a few rows from disk.

By default the values are not checked at load (`verify=False`; a file with saved results is read once anyway, see above). With `verify=True` the load reads
the whole payload once and compares it with the checksum `pc.save` wrote: a file damaged since it
was saved (one flipped bit on a disk or in a copy) raises `ValueError` instead of loading as a
different matrix. On a 10-core Windows PC a causal set of 30,000 elements (a 56 MB file) loads in
17 ms, and in 50 ms with `verify=True`. Check files that crossed a network or a USB stick;
skip it for a file larger than RAM of which you read a part.

```python
c3 = pc.load(d / "c.pycauset", verify=True)   # one read of the payload
print(c3.n)                                   # 200
```

## Changing a loaded matrix

A loaded matrix is mapped copy-on-write: you can write into it, and the file never changes. Save
it to keep the change.

```python
L = pc.load(d / "A.pycauset")
L[0, 0] = 10.0
print(pc.load(d / "A.pycauset")[0, 0])        # 1.0: the file is unchanged
pc.save(L, d / "A.pycauset")                  # now it is
print(pc.load(d / "A.pycauset")[0, 0])        # 10.0
```

The pages you write that way are held in RAM (or swap), outside the memory reserve. To modify
much of a loaded matrix larger than free RAM, take `pc.load(path).copy()` first: the copy is
placed like any new object, in a temporary file if need be
([[guides/Storage and Memory|Storage and Memory]]).

Leave a file in place while an object loaded from it lives. Deleting it, or replacing it with
`pc.save`, is safe; truncating it or rewriting it in place from another program ends the process
with a bus error at the next read, as for any memory-mapped file (NumPy's `np.load(mmap_mode="r")`
behaves the same).

## NumPy files

PyCauset reads and writes NumPy's `.npy` and `.npz`, for pipelines that already use them:

```python
pc.save_npy(pc.matrix([ [1, 2], [3, 4] ]), d / "m.npy")
print(np.load(d / "m.npy").tolist())           # [ [1, 2], [3, 4] ]

np.save(d / "a.npy", np.arange(6.0).reshape(2, 3))
a = pc.load_npy(d / "a.npy")                   # memory-mapped while it is read
print(type(a).__name__, a.shape)               # DenseMatrix (2, 3)

pc.save_npz(pc.vector([1.0, 2.0]), d / "v.npz", key="v")
print(pc.load_npz(d / "v.npz", key="v").shape)  # (2,)
```

`pc.convert_file(src, dst)` converts between `.pycauset`, `.npy` and `.npz` in any direction,
reading the formats from the suffixes (`dst_format=` when a suffix does not say):

```python
pc.convert_file(d / "A.pycauset", d / "A.npy")
pc.convert_file(d / "A.npy", d / "A_again.pycauset")
np.savez(d / "bundle.npz", matrix0=np.eye(3), vector0=np.arange(3.0))
v = pc.load(pc.convert_file(d / "bundle.npz", d / "vec.pycauset", npz_key="vector0"))
print(type(v).__name__, v.shape)               # DenseVector (3,)
```

A NumPy file holds an array and nothing else: no class, view, seed or saved results. A
symmetric matrix comes back from `.npy` as a `DenseMatrix` (build the class again with
`pc.symmetric(...)`), and an `.npz` source without `npz_key` gives its alphabetically first
array. NumPy has no `complex_float16`: it is written as `complex64` and reads back as
`complex_float32`. Writing a NumPy file builds the whole array in RAM first, so the export's
size guard applies (`allow_huge=True` to go past it;
[[guides/Storage and Memory|Storage and Memory]]). A causal set is not an array: write its causal
matrix, `pc.save_npy(c.C, path)`.

## Block matrices

A block matrix is saved as a small container plus a sibling directory of its blocks,
`<name>.blocks.<token>/` (a new directory per save, named in the container; the previous one is
deleted once the container is replaced). Each block's identity is pinned in the container, and
`load` refuses a mix of blocks from different saves. To copy or move a saved block matrix, copy
the file and its `.blocks.<token>` directory together, into the same directory, without renaming
them.

```python
I2 = pc.matrix(((1.0, 0.0), (0.0, 1.0)))
BM = pc.matrix(((I2, I2), (I2, I2)))           # a 4 x 4 BlockMatrix of 2 x 2 blocks
pc.save(BM, d / "bm.pycauset")
print(type(pc.load(d / "bm.pycauset")).__name__)  # BlockMatrix
```

Every other object is one self-contained file, which you can copy, move, rename or send as it is.

## See also

- [[docs/functions/pycauset.save.md|pycauset.save]] and [[docs/functions/pycauset.load.md|pycauset.load]]
- [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]
- [[docs/functions/pycauset.save_npy.md|pycauset.save_npy]], [[docs/functions/pycauset.load_npy.md|pycauset.load_npy]], [[docs/functions/pycauset.save_npz.md|pycauset.save_npz]], [[docs/functions/pycauset.load_npz.md|pycauset.load_npz]]
- [[guides/The PyCauset File Format|The PyCauset File Format]]: the file's parts, the checksum, how attributes travel
- [[guides/Storage and Memory|Storage and Memory]]: RAM, temporary files, bigger than RAM
- [[guides/Lazy Evaluation|Lazy Evaluation]]: why the save is where the time goes
- [[guides/Numpy Integration|NumPy Integration]]
