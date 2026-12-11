# Saving and Loading Data

[`pc.save`](../docs/functions/pycauset.save.md) writes a matrix, a vector, a block matrix or a
causal set to one `.pycauset` file, and [`pc.load`](../docs/functions/pycauset.load.md) reads it
back exactly as it was. The file is self-contained: copy it, move it, rename it or send it as it
is. (A block matrix is a file plus a folder, see [below](#block-matrices).)

## Save and load

```pycon
>>> import pycauset as pc
>>> A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> pc.save(A, "A.pycauset")
>>> pc.load("A.pycauset")
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
```

`A.save("A.pycauset")` does the same as `pc.save(A, "A.pycauset")`. Missing folders on the way to
the path are created.

## What a file keeps

A load returns the object you saved, not a plain array of numbers:

| Saved | Comes back as |
|---|---|
| the class ([`SymmetricMatrix`](../docs/classes/matrix/pycauset.SymmetricMatrix.md), [`TriangularMatrix`](../docs/classes/matrix/pycauset.TriangularMatrix.md), [`DiagonalMatrix`](../docs/classes/matrix/pycauset.DiagonalMatrix.md), ...) | the same class, with the same packed storage |
| the dtype | the same dtype |
| a transposed, scaled or conjugated matrix (`2.5 * A.T`) | the same, without a copy of the data |
| a result not yet computed (`C - C.T`, `A.dot(B)`) | its values: the save computes them |
| results already computed from the matrix (determinant, inverse, eigenvalues, ...) | the same results, not computed again |
| a causal set | a [`CausalSet`](../docs/classes/spacetime/pycauset.CausalSet.md), with coordinates if it was sprinkled |

A symmetric matrix comes back symmetric:

```pycon
>>> S = pc.symmetric([ [2.0, 1.0], [1.0, 3.0] ])
>>> pc.save(S, "S.pycauset")
>>> pc.load("S.pycauset")
SymmetricMatrix([[2., 1.],
                 [1., 3.]], dtype=float64)
```

A transposed and scaled matrix comes back transposed and scaled
([[guides/Lazy Evaluation|Lazy Evaluation]] explains these views):

```pycon
>>> pc.save(2.5 * A.T, "V.pycauset")
>>> pc.load("V.pycauset")
DenseMatrix([[ 2.5,  7.5],
             [ 5. , 10. ]], dtype=float64)
```

A lazy result, such as the antisymmetric `C - C.T` of a causal matrix, is stored as its values:

```pycon
>>> C = pc.causal_matrix(4, seed=3)
>>> pc.save(C - C.T, "D.pycauset")
>>> pc.load("D.pycauset")
AntiSymmetricMatrix([[ 0,  1,  1,  0],
                     [-1,  0,  1,  1],
                     [-1, -1,  0,  1],
                     [ 0, -1, -1,  0]], dtype=int8)
```

## Saving computes lazy results

A product such as `A.dot(B)` is not computed until its values are needed
([[guides/Lazy Evaluation|Lazy Evaluation]]). `A @ B` means the same as `A.dot(B)`. A save needs
every value, so it computes the product and then writes it:

```pycon
>>> ones = pc.ones((3, 3))
>>> B = 2 * ones.dot(ones)
>>> B.is_lazy
True
>>> pc.save(B, "B.pycauset")
>>> pc.load("B.pycauset")
DenseMatrix([[6., 6., 6.],
             [6., 6., 6.],
             [6., 6., 6.]], dtype=float64)
```

A save is therefore often where the time of the earlier lines is spent. To time a computation,
see [[guides/howto/Time an Operation|Time an Operation]].

## Causal sets

A causal set is saved with its causal matrix, its spacetime and its seed
([[guides/Causal Sets|Causal Sets]]). [`c.save(path)`](../docs/classes/spacetime/pycauset.CausalSet.md)
is the same as `pc.save(c, path)`. A sprinkled set comes back with its coordinates, made again
from the seed. `c.coordinates([0])` gives those of element 0:

```pycon
>>> c = pc.causet(200, seed=7)
>>> c.save("c.pycauset")
>>> c2 = pc.load("c.pycauset")
>>> c2
<CausalSet n=200 spacetime=MinkowskiDiamond(dimension=2) seed=7>
>>> c2.coordinates([0])
array([[0.03721181, 0.02690298]])
```

The file takes about n(n-1)/16 bytes: 8 KB for these 200 elements.

The seed describes the order the set was sprinkled with. If you edit the causal matrix by hand
(`c.C[i, j] = ...`), the order is no longer that sprinkle, so the file keeps the order alone and
the loaded set has no seed and no coordinates.

## Computed results come back

PyCauset remembers results such as the determinant, trace, norms and eigenvalues of a matrix, and
inverses, eigenvectors and factorizations up to 64 MiB each, until the matrix changes
([[guides/Lazy Evaluation|Lazy Evaluation]]). `pc.save` writes them into the file and `pc.load`
brings them back, so they are not computed again:

```pycon
>>> M = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
>>> pc.det(M)
10.0
>>> pc.save(M, "M.pycauset")
>>> pc.det(pc.load("M.pycauset"))
10.0
```

Saved results are reused only when the file was written by the same PyCauset version and the
values are unchanged; otherwise they are computed again. Editing the loaded matrix discards them,
as it does for any matrix ([[guides/The PyCauset File Format|The PyCauset File Format]]).

## Opening files larger than RAM

`pc.load` does not read the data up front, so opening a very large file is fast and only the
parts you use are read from disk.

By default the values are not checked at load. `pc.load(path, verify=True)` reads them all once
and compares them with the checksum that `pc.save` wrote, and raises `ValueError` if the file was
damaged since it was saved. Use it for files that came over a network or from a backup; skip it
for very large files you only partly read
([[guides/The PyCauset File Format|The PyCauset File Format]] shows it catching a damaged file).

## Changing a loaded matrix

You can edit a loaded matrix; the file stays as it was until you save:

```pycon
>>> L = pc.load("A.pycauset")
>>> L[0, 0] = 10.0
>>> pc.load("A.pycauset")[0, 0]
1.0
>>> pc.save(L, "A2.pycauset")
>>> pc.load("A2.pycauset")[0, 0]
10.0
```

Editing a very large loaded matrix uses RAM; for heavy edits take a
[`copy()`](../docs/classes/matrix/pycauset.MatrixBase.md) first (`pc.load(path).copy()`), which
is placed like any new matrix, in a temporary file if need be
([[guides/Storage and Memory|Storage and Memory]]).

A save is atomic: the new file is written next to the target and renamed over it only once
complete, so a crash leaves the old file or the new one, never a mixture. Saving over a file you
have loaded is safe. Do not edit a saved file with another program while a loaded matrix is
using it.

## NumPy files

NumPy's `.npy` holds one array, and `.npz` bundles several arrays in one file.
[`pc.save_npy`](../docs/functions/pycauset.save_npy.md) and
[`pc.save_npz`](../docs/functions/pycauset.save_npz.md) write them from a
[`pc.matrix`](../docs/functions/pycauset.matrix.md) or a
[`pc.vector`](../docs/functions/pycauset.vector.md), and
[`pc.load_npy`](../docs/functions/pycauset.load_npy.md) and
[`pc.load_npz`](../docs/functions/pycauset.load_npz.md) read them. The save functions return the
path they wrote:

```pycon
>>> import numpy as np
>>> np.load(pc.save_npy(A, "A.npy"))
array([[1., 2.],
       [3., 4.]])
>>> pc.load_npy("A.npy")
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
>>> pc.load_npz(pc.save_npz(pc.vector([1.0, 2.0]), "v.npz", key="v"), key="v")
DenseVector([1., 2.], dtype=float64)
```

[`pc.convert_file(src, dst)`](../docs/functions/pycauset.convert_file.md) converts a file between
`.pycauset`, `.npy` and `.npz` in either direction, reading the formats from the suffixes, and
returns the path it wrote. For an `.npz` with several arrays, `npz_key=` picks one:

```pycon
>>> pc.load_npy(pc.convert_file("A.pycauset", "A2.npy"))
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
```

A NumPy file holds the values and nothing else:

| Saved to NumPy | What is lost |
|---|---|
| a symmetric or other structured matrix | it comes back as a [`DenseMatrix`](../docs/classes/matrix/pycauset.DenseMatrix.md); build the class again with [`pc.symmetric`](../docs/functions/pycauset.symmetric.md) |
| a transposed or scaled matrix, a seed, computed results | they are not stored |
| `complex_float16` | NumPy has no such type: it is written as `complex64` and reads back as `complex_float32` |
| a causal set | it is not an array: write its causal matrix with [`pc.save_npy(c.C, path)`](../docs/functions/pycauset.save_npy.md) |

An `.npz` read without `npz_key` gives its alphabetically first array. Writing a NumPy file
builds the whole array in RAM first, so the export size guard applies (`allow_huge=True` goes
past it; [[guides/Storage and Memory|Storage and Memory]]).

## Block matrices

A [`BlockMatrix`](../docs/classes/matrix/pycauset.BlockMatrix.md) is a matrix whose entries are
matrices ([[internals/Block Matrices|Block Matrices]]). It is saved as a small file plus a folder
of its blocks next to it, `<name>.blocks.<token>/`:

```pycon
>>> I = pc.identity(2)
>>> BM = pc.matrix([ [I, I], [I, I] ])       # a 4 x 4 matrix of 2 x 2 blocks
>>> pc.save(BM, "bm.pycauset")
>>> pc.load("bm.pycauset")
BlockMatrix(shape=(4, 4), grid=2x2, dtype=float64)
row_partitions=[0, 2, 4]
col_partitions=[0, 2, 4]
[0] 2x2:float64:leaf | 2x2:float64:leaf
[1] 2x2:float64:leaf | 2x2:float64:leaf
```

Each save makes a new blocks folder and deletes the previous one. To copy or move a saved block
matrix, copy the file and its `.blocks.<token>` folder together, unchanged, into the same folder.

## See also

- [[guides/The PyCauset File Format|The PyCauset File Format]]: the file's parts, the checksum
- [[guides/Storage and Memory|Storage and Memory]]: RAM, temporary files, bigger than RAM
- [[guides/Lazy Evaluation|Lazy Evaluation]]: why the save is where the time goes
- [[guides/Numpy Integration|NumPy Integration]]
