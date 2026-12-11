# The PyCauset File Format

This page describes what is inside a `.pycauset` file, what survives a save and a load, and how
to check that a file has not been damaged. If you only want to save and load, see
[[guides/Saving and Loading Data|Saving and Loading Data]]. The byte layout, for writers of other
tools, is in [[internals/PyCauset Container Format|PyCauset Container Format]].

## Four parts

![The parts of a saved matrix file: header, payload, computed results, metadata](../docs/assets/figures/pycauset_file_layout.png)

1. **The header.** A fixed-size block that identifies the file as a PyCauset file and says where
   the other parts are.
2. **The payload.** The matrix's values as it stores them in memory. A matrix with structure
   stores only what it needs: a triangular matrix its triangle, a diagonal matrix its diagonal
   ([[guides/Matrix Guide|Matrix Guide]]).
3. **Computed results** (when there are any). Results that are matrices or vectors, such as a
   saved inverse or a vector of eigenvalues, stored after the payload.
4. **The metadata.** A small record of what the payload means: its class, dtype, view, seed and
   the numbers computed from it.

The figure shows a saved 256 x 256 float64 matrix together with its inverse.

A causal matrix stores one bit per pair of elements, so a causal set of 1,000 elements takes
about 66 KB, against 8 MB for the same matrix as a dense float64 NumPy array.

## What travels where

A PyCauset matrix carries more than its values: its class, its dtype, a view (a factor, a
transpose or a conjugation), sometimes a seed, and results computed from it. This table shows
what is kept when you compute with a matrix, copy it, or save and load it. `S` is a symmetric
matrix and `C` a causal matrix.

| What | Through an operation | Through `.copy()` | Through save and load |
|---|---|---|---|
| class | follows the operation's rule: `S + S` is symmetric, `S.dot(S)` dense | kept | kept |
| dtype | follows NumPy's promotion, with the smallest integer that holds the result | kept | kept |
| view (factor, `.T`, `.conj()`) | a view of a view folds into one (`2 * (3 * A)` has factor 6) | written into the values | kept as a view |
| lazy result (`C - C.T`, `A.dot(B)`) | read directly where it can be | stored | stored (the save computes it) |
| seed | kept by views of the same storage (`C.T`); a computed result has none | dropped | kept |
| computed results (determinant, inverse, ...) | answered for scaled and transposed views where the math allows (`det(2.5 * A)` from `det(A)`) | not carried | kept, for the same version and the same values |
| a write into the matrix | discards its computed results (and a causal set's seed and coordinates) | | the file is never changed by it |

The seed is the number a causal matrix was sprinkled with. A copy is a new matrix that has not
been sprinkled, so it has none. [[guides/Matrix Guide|The Matrix Guide]] lists what each
operation returns for each class, and [[guides/Lazy Evaluation|Lazy Evaluation]] which results
are views.

```pycon
>>> import pycauset as pc
>>> S = pc.symmetric([ [2.0, 1.0], [1.0, 3.0] ])
>>> S + S
SymmetricMatrix([[4., 2.],
                 [2., 6.]], dtype=float64)
>>> S.dot(S)
DenseMatrix([[ 5.,  5.],
             [ 5., 10.]], dtype=float64)
```

A causal matrix made by [`pc.causal_matrix`](../docs/functions/pycauset.causal_matrix.md) keeps
its seed in a transposed view, and a save keeps the view and the seed:

```pycon
>>> C = pc.causal_matrix(6, seed=1)
>>> C.seed, C.T.seed, C.dot(C).seed
(1, 1, 0)
>>> pc.save(C.T, "CT.pycauset")
>>> X = pc.load("CT.pycauset")
>>> X.is_transposed(), X.seed
(True, 1)
```

## Computed results in a file

PyCauset keeps results such as the determinant, trace, norms and eigenvalues with a matrix, and a
save writes them into the file
([[guides/Saving and Loading Data|Saving and Loading Data]] shows it). A load takes them over
only when the file was written by the same PyCauset version, the matrix has the same shape,
class and view, and the payload still matches the checksum it was saved with. Otherwise they are
dropped, with a [`PyCausetStorageWarning`](../docs/classes/core/pycauset.PyCausetWarning.md),
and computed again when asked for. A payload changed by another program therefore does not
serve an old determinant.

## The checksum and `verify=`

Every save writes a checksum of the payload. Every load checks the header and the metadata; the
payload, which can be tens of gigabytes, is checked only when you ask with
[`pc.load(path, verify=True)`](../docs/functions/pycauset.load.md). To see it work, flip one bit
of a saved matrix on disk (the payload starts at byte 4,096; this flips a bit of `A[0, 1]`):

```pycon
>>> A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
>>> pc.save(A, "A.pycauset")
>>> with open("A.pycauset", "r+b") as f:
...     _ = f.seek(4096 + 8)
...     byte = f.read(1)
...     _ = f.seek(4096 + 8)
...     _ = f.write(bytes([byte[0] ^ 1]))
>>> pc.load("A.pycauset", verify=True)
Traceback (most recent call last):
  ...
ValueError: invalid file: the payload of ... does not match its checksum ...
```

Without `verify=True` the file opens as it is, with the damaged value 2.0000000000000004 where
there should be 2.0. `verify=True` reads the payload once from start to end. Use it for files
that came over a network, from a USB stick or from a backup. A file that carries computed
results is read once at load anyway, to confirm that the saved results still belong to these
values.

## Reading a file lazily

`pc.load` does not read the payload. It checks the header and metadata and maps the payload into
memory: the operating system reads from disk only the parts an operation touches, and keeps the
recently used ones in memory. So opening a very large file is fast, it can be larger than RAM,
and a scan over it runs at the disk's speed the first time and can be faster after that
([[guides/Storage and Memory|Storage and Memory]]).

Writing into a loaded matrix never changes the file. The file changes only when you save over
it, and that replaces it whole.

## Files you will see

| File | What it is |
|---|---|
| `name.pycauset` | a saved snapshot, written only by `pc.save` |
| `name.pycauset.blocks.<token>/` | the blocks of a saved block matrix; copy it with the file |
| a hidden `.name.pycauset.<random>.part` | a save in progress; if a save was killed, it can be deleted |

A save writes a new file next to the target and renames it over the target when it is complete,
so a reader sees the old file or the new one, not a mixture. The temporary files of large working
matrices are a separate matter ([[guides/Storage and Memory|Storage and Memory]]).

## Versions and NumPy files

Files written by one PyCauset version may not load in another. To exchange data with other
tools, NumPy's `.npy` and `.npz` carry the values alone
([[guides/Saving and Loading Data|Saving and Loading Data]]).

## See also

- [[guides/Saving and Loading Data|Saving and Loading Data]]: `save`, `load`, NumPy files
- [[guides/Storage and Memory|Storage and Memory]]: RAM, temporary files, bigger than RAM
- [[internals/PyCauset Container Format|PyCauset Container Format]]: the byte layout
- [[internals/Storage Semantics|Storage Semantics]]: snapshot rules for contributors
- [[guides/Matrix Guide|Matrix Guide]]: the structure classes a file records
