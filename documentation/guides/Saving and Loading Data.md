# Saving and Loading Data

[`pc.save`](../docs/functions/pycauset.save.md) writes a matrix, a vector or a causal set to
one `.pycauset` file, and [`pc.load`](../docs/functions/pycauset.load.md) reads it back exactly
as it was. The file is self-contained: copy it, move it, rename it or send it as it is.

## Save and load

```pycon
>>> import pycauset as pc
>>> A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> pc.save(A, "A.pycauset")
>>> pc.load("A.pycauset")
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
```

`A.save("A.pycauset")` does the same as [`pc.save(A, "A.pycauset")`](../docs/functions/pycauset.save.md). Missing folders on the way to
the path are created.

## What a file keeps

A load returns the object you saved, not a plain array of numbers:

| Saved | Comes back as |
|---|---|
| the class ([`SymmetricMatrix`](../docs/classes/matrix/pycauset.SymmetricMatrix.md), [`TriangularMatrix`](../docs/classes/matrix/pycauset.TriangularMatrix.md), [`DiagonalMatrix`](../docs/classes/matrix/pycauset.DiagonalMatrix.md), ...) | the same class, with the same packed storage |
| the dtype | the same dtype |
| a transposed, scaled or conjugated matrix (`2.5 * A.T`) | the same values |
| a result not yet computed (`A.dot(B)`) | its values: the save computes them |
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

## Saving computes lazy results

A product such as `A.dot(B)` is not computed until its values are needed
([[guides/Lazy Evaluation|Lazy Evaluation]]). A save needs every value, so it computes the
product and then writes it:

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

A causal set ([[guides/Causal Sets|Causal Sets]]) is saved with its causal matrix, the region
it was sprinkled into and its seed, so it comes back with the coordinates of its events too.
[`c.save(path)`](../docs/classes/spacetime/pycauset.CausalSet.md) is the same as
[`pc.save(c, path)`](../docs/functions/pycauset.save.md):

```pycon
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=7)
>>> c.save("c.pycauset")
>>> c2 = pc.load("c.pycauset")
>>> c2
<CausalSet n=200 points in MinkowskiDiamond(dimension=2) seed=7>
>>> c2.coordinates([0])
array([[0.02547155, 0.00926721]])
```

A sprinkled set's file holds its points (n x d float64), its spacetime and its seed: 8 KB for
these 200 elements, half of it the file's 4 KB header. `pc.save(c, path, keep_matrix=True)` also
writes the causal matrix, about n(n-1)/16 bytes, so that a load does not rebuild it.

A sprinkled set whose points you moved (`c.coordinates()` is writable) is no longer the sprinkle
its seed describes, so it is saved, and comes back, with its points and spacetime but without a
seed.

## Notes in a file

`pc.save(obj, path, attrs={...})` keeps your own notes in the file: the run's parameters, where
the data came from, anything you would otherwise write in a separate notes file that can drift
from the data. [`pc.info`](../docs/functions/pycauset.info.md) reads them back without loading
the values, beside what PyCauset records itself (its version, the machine and the settings, the
date):

```pycon
>>> pc.save(c, "c.pycauset", attrs={"note": "first sprinkle", "run": 12})
>>> pc.info("c.pycauset")["attrs"]
{'note': 'first sprinkle', 'run': 12}
```

A causal set drawn in the causal set builder carries a note of where it was drawn
(`c.drawn`: "Drawn with pc.build()", or "Drawn in the online causal set builder"), kept
through saves, loads and copies and shown as `pc.info(path)["drawn"]`, apart from your attrs.
`c.drawn = None` removes it before a save.

## Computed results come back

PyCauset remembers results such as the determinant, norms, eigenvalues and factorisations of a
matrix until the matrix changes ([[guides/Lazy Evaluation|Lazy Evaluation]]). For a large
matrix they can take minutes to compute. [`pc.save`](../docs/functions/pycauset.save.md) writes them into the file and [`pc.load`](../docs/functions/pycauset.load.md)
brings them back, so they are not computed again:

```pycon
>>> M = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
>>> pc.det(M)
10.0
>>> pc.save(M, "M.pycauset")
>>> pc.det(pc.load("M.pycauset"))
10.0
```

A file written by another PyCauset version has its results computed again, and editing the
loaded matrix discards them, as it does for any matrix.

## Opening files larger than RAM

[`pc.load`](../docs/functions/pycauset.load.md) does not read the data up front, so opening a very large file is fast and only the
parts you use are read from disk, unless the file carries results computed before the save (a determinant, a sum, eigenvalues):
those are trusted only after one read of the values against their checksum, so such a load reads
the whole file once.

By default the values are not checked at load. [`pc.load(path, verify=True)`](../docs/functions/pycauset.load.md) reads them all once
and compares them with the checksum that [`pc.save`](../docs/functions/pycauset.save.md) wrote, and raises `ValueError` if the file was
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

Saving over the file you loaded from is safe: a crash during a save leaves the old file or the
new one, never a mixture.

## NumPy files

NumPy's `.npy` holds one array, and `.npz` several arrays by name.
[`pc.save_npy`](../docs/functions/pycauset.save_npy.md) and
[`pc.load_npy`](../docs/functions/pycauset.load_npy.md) write and read the first (the save
functions return the path they wrote):

```pycon
>>> import numpy as np
>>> path = pc.save_npy(A, "A.npy")
>>> np.load(path)
array([[1., 2.],
       [3., 4.]])
>>> pc.load_npy("A.npy")
DenseMatrix([[1., 2.],
             [3., 4.]], dtype=float64)
```

[`pc.save_npz`](../docs/functions/pycauset.save_npz.md) and
[`pc.load_npz`](../docs/functions/pycauset.load_npz.md) do the same for one array of an `.npz`
archive, named by `key=`, and [`pc.convert_file`](../docs/functions/pycauset.convert_file.md)
converts a file between `.pycauset`, `.npy` and `.npz`, reading the formats from the suffixes:

```pycon
>>> path = pc.convert_file("A.pycauset", "A2.npy")
>>> pc.load_npy(path)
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

Writing a NumPy file streams the values into it a panel of rows at a time, so a matrix larger
than the memory is written as one, and the file is replaced only once complete. Reading one maps
it, as `pc.load` maps a `.pycauset` file: nothing is read until it is used. Leave a mapped file in
place while the loaded object lives (`pc.save_npy` over it is safe; `np.save` over it rewrites it
in place and ends the process at the next read), or load it with `mmap_mode=None` for a copy.

## Block matrices

A [`BlockMatrix`](../docs/classes/matrix/pycauset.BlockMatrix.md), a matrix held as a grid of
smaller ones ([[guides/Matrix Guide|Matrix Guide]]), saves and loads like any other:

```pycon
>>> I = pc.identity(2)
>>> pc.save(pc.matrix([ [I, I], [I, I] ]), "bm.pycauset")
>>> pc.load("bm.pycauset").shape
(4, 4)
```

Its blocks are sections of the same file, each in its own class and dtype (a causal block stays
bits), so it is one file like any other.

## See also

- [[guides/The PyCauset File Format|The PyCauset File Format]]: the file's parts, the checksum
- [[guides/Storage and Memory|Storage and Memory]]: RAM, temporary files, bigger than RAM
- [[guides/Lazy Evaluation|Lazy Evaluation]]: why the save is where the time goes
- [[guides/Numpy Integration|NumPy Integration]]
