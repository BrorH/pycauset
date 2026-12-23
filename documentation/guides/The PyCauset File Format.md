# The PyCauset File Format

A `.pycauset` file keeps a matrix as PyCauset holds it:

- **Compact.** The causal matrix of 1,000 elements takes about 70 KB, against 8 MB as a dense
  float64 NumPy array.
- **Complete.** The class, the dtype and the results already computed from it come back on load.
- **Quick to open.** Loading takes milliseconds whatever the size, and the file can be larger
  than RAM. A file that carries computed results is read once at load, to check them.

A file written by one PyCauset version may not load in another (see
[Versions and NumPy files](#versions-and-numpy-files)). This page describes what is inside, what survives a save and a load, and how to check that a file
has not been damaged. If you only want to save and load, see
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
   the numbers computed from it; where the file comes from (the PyCauset version that wrote it,
   the date, the platform); and your own `attrs`.

The figure shows the parts of a saved 256 x 256 float64 matrix whose inverse was computed before
the save.

## What travels where

A PyCauset matrix carries more than its values: its class, its dtype, a view (`2 * A` or `A.T`
is the same storage with a factor or a transpose), for a sprinkled causal matrix the seed it was
sprinkled with, and results computed from it. A save and load keeps all of them; a `.copy()`
keeps the values, class and dtype only.

??? note "Every part, through an operation, a copy and a save"

    | What | Through an operation | Through `.copy()` | Through save and load |
    |---|---|---|---|
    | class | follows the operation ([[guides/Matrix Guide|Matrix Guide]]) | kept | kept |
    | dtype | follows the operation | kept | kept |
    | view (factor, `.T`, `.conj()`) | a view of a view folds into one (`2 * (3 * A)` has factor 6) | written into the values | kept as a view |
    | lazy result over a causal matrix's bits (`C - C.T`, `C + C.T`, `2.5 * C`, the Pauli-Jordan operator) | read directly where it can be | stored | kept as the same lazy view: the file holds the bits (iΔ of 4,000 elements: 1 MB, not 128 MB) |
    | other lazy results (`A + A`, `A.dot(B)`) | read directly where it can be | stored | stored (the save computes it) |
    | seed | kept by views of the same storage (`C.T`); a computed result has none | dropped | kept |
    | computed results (determinant, inverse, ...) | answered for scaled and transposed views where the math allows (`det(2.5 * A)` from `det(A)`) | not carried | kept, for the same version and the same values |
    | a write into the matrix | discards its computed results (a causal set's matrix is written through its source: the matrix of a set made from one, the coordinates of a sprinkled set, which drops its seed) | | the file is never changed by it |

A copy is a new matrix that was never sprinkled, so it has no seed (shown as 0, as for a computed
result). A causal matrix made by [`pc.causal_matrix`](../docs/functions/pycauset.causal_matrix.md) keeps
its seed in a transposed view, and a save keeps the view and the seed:

```pycon
>>> import pycauset as pc
>>> C = pc.causal_matrix(6, seed=1)
>>> C.seed, C.T.seed, C.dot(C).seed
(1, 1, 0)
>>> pc.save(C.T, "CT.pycauset")
>>> X = pc.load("CT.pycauset")
>>> X.is_transposed(), X.seed
(True, 1)
```

## Computed results in a file

Results such as the determinant, trace, norms and eigenvalues are saved with a matrix and come
back on load, so they are not computed again
([[guides/Saving and Loading Data|Saving and Loading Data]] shows it). A saved result is never
wrong for the values you load: it is used only when the file comes from the same PyCauset
version, with the same shape, class and view, and values that still match their checksum. The
load checks that with one read of the values, so a file with saved results is read whole when it
is loaded. Otherwise it is dropped with a
[`PyCausetStorageWarning`](../docs/classes/core/pycauset.PyCausetWarning.md) and computed again
when you ask for it.

## The checksum and `verify=`

For a file that came over a network, from a USB stick or from a backup, load it with
[`pc.load(path, verify=True)`](../docs/functions/pycauset.load.md): it checks the values against
the checksum every save writes, and raises `ValueError` if a single bit has changed. Without it,
a load checks only the header and the metadata, since the values can be tens of gigabytes (and
the values too when the file carries saved results, above). Here
one bit of `A[0, 1]` is flipped on disk (the values start at byte 4,096):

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
there should be 2.0. `verify=True` reads the values once from start to end. A file that carries computed
results is read once at load anyway, to confirm that the saved results still belong to these
values.

## Reading a file lazily

[`pc.load`](../docs/functions/pycauset.load.md) does not read the payload. It checks the header and metadata and maps the payload into
memory: the operating system reads from disk only the parts an operation touches, and keeps the
ones used last in memory. So opening a very large file is fast (unless it carries saved results, which are checked first), it can be larger than RAM,
and a scan over it runs at the disk's speed the first time and can be faster after that
([[guides/Storage and Memory|Storage and Memory]]).

Writing into a loaded matrix never changes the file. The file changes only when you save over
it, and that replaces it whole.

## Files you will see

| File | What it is |
|---|---|
| `name.pycauset` | a saved snapshot, written only by [`pc.save`](../docs/functions/pycauset.save.md) |
| a hidden `.name.pycauset.<machine>-<process>.<random>.part` | a save in progress; one a killed save left is deleted by the first save into that directory from a PyCauset process started after it, on the same machine |

A save writes a new file next to the target and renames it over the target when it is complete,
so a reader sees the old file or the new one, not a mixture. The temporary files of large working
matrices are a separate matter ([[guides/Storage and Memory|Storage and Memory]]).

## Where a file comes from

Every file records the PyCauset version that wrote it (with its git commit when PyCauset runs
from a source checkout), when it was saved (local time with its offset from UTC), the platform,
the NumPy and BLAS versions, the revision of the sampler that draws sprinkled points, the
machine's cores and RAM, and the settings at the save (the memory limit, lazy mode, the thread
count): what helps to tell why two files differ. Nothing names you or your machine: no user or
host name, no paths, no place. A causal set drawn in the causal set builder also records where
(`pc.info(path)["drawn"]`, [[guides/Drawing Causal Sets|Drawing Causal Sets]]). [`pc.save(..., attrs=...)`](../docs/functions/pycauset.save.md)
keeps your own record beside it, such as the run's parameters, so it cannot drift from the data
the way a separate notes file can. [`pc.info`](../docs/functions/pycauset.info.md) reads all of it
from the file's header, without loading the values:

```pycon
>>> pc.save(pc.identity(3), "eye.pycauset", attrs={"n": 3, "note": "test"})
>>> meta = pc.info("eye.pycauset")
>>> meta["shape"], meta["attrs"]
((3, 3), {'n': 3, 'note': 'test'})
```

## Versions and NumPy files

PyCauset is in an early stage, and a file written by one version may not load in another
(`pc.info` shows the format revision). A PyCauset reads its own revision only (this one: 3) and
refuses any other with a message saying so. Saving again in the PyCauset that wrote it writes the
same revision, so the way across is the values: `pc.save_npy` there and `pc.load_npy` here (a
file of a newer revision needs a newer PyCauset). For
data you want to keep or share with other tools, also save the values as NumPy's `.npy` or
`.npz`, which carry the values alone
([[guides/Saving and Loading Data|Saving and Loading Data]]).

## See also

- [[guides/Saving and Loading Data|Saving and Loading Data]]: `save`, `load`, NumPy files
- [[guides/Storage and Memory|Storage and Memory]]: RAM, temporary files, bigger than RAM
- [[internals/PyCauset Container Format|PyCauset Container Format]]: the byte layout
- [[internals/Storage Semantics|Storage Semantics]]: snapshot rules for contributors
- [[guides/Matrix Guide|Matrix Guide]]: the structure classes a file records
