# Storage and Memory

PyCauset decides whether a matrix goes in RAM or in a file on disk, and every operation works the
same on either. This page shows how to see where a matrix is and how to steer that. Files you
want to keep are the subject of [[guides/Saving and Loading Data|Saving and Loading Data]].

## RAM or file

A new matrix or vector is placed once, when it is made. A matrix of at most 1 GiB (the *memory
threshold*) goes to RAM if it fits beside the *memory reserve*, the RAM PyCauset leaves free for
the rest of the machine. Anything else goes to a temporary file in the *backing directory*: a
file on disk that the matrix reads and writes as if it were memory (a memory-mapped file).

A matrix's [`backing_file`](../docs/classes/matrix/pycauset.MatrixBase.md) says where it was
placed: `':memory:'` for RAM, or the path of its file. Its `is_temporary` says whether the
storage goes away with the object, as it does for RAM and for these files:

```pycon
>>> import pycauset as pc
>>> pc.zeros((100, 100)).backing_file
':memory:'
```

[`pc.set_memory_threshold`](../docs/functions/pycauset.set_memory_threshold.md) lowers the
threshold, which sends a smaller matrix to a file. The temporary files go to the folder given to
[`pc.set_backing_dir`](../docs/functions/pycauset.set_backing_dir.md); here it is the current
folder, so that the example leaves nothing elsewhere:

```pycon
>>> folder = pc.set_backing_dir(".")      # returns the folder
>>> pc.set_memory_threshold(1_000_000)      # bytes
1000000
>>> big = pc.zeros((1000, 1000))            # 8,000,000 bytes of float64
>>> big.backing_file.endswith(".pycauset-tmp")
True
>>> big.is_temporary
True
>>> pc.set_memory_threshold(None)           # back to the default, 1 GiB
1073741824
```

Nothing else changes for a file-backed matrix. Indexing, arithmetic, products, printing and
saving work the same, and the results are the same bits as in RAM.

A matrix stays where it was placed: PyCauset never moves an existing matrix to disk to make room,
so under memory pressure it is new results that go to files. A matrix opened with
[`pc.load`](../docs/functions/pycauset.load.md) is stored in the saved file itself
([[guides/Saving and Loading Data|Saving and Loading Data]]).

## Settings

| Setting | Default | Change it when |
|---|---|---|
| [`set_memory_threshold`](../docs/functions/pycauset.set_memory_threshold.md), [`get_memory_threshold`](../docs/functions/pycauset.get_memory_threshold.md) | 1 GiB | you want smaller (or larger) matrices in files. `None` restores the default |
| [`set_backing_dir`](../docs/functions/pycauset.set_backing_dir.md) | `.pycauset/` in the working directory at import | the disk there has too little room. Call it right after import |
| [`set_memory_reserve`](../docs/functions/pycauset.set_memory_reserve.md), [`get_memory_reserve`](../docs/functions/pycauset.get_memory_reserve.md) | 10% of RAM, at most 2 GiB | other programs need more RAM while PyCauset works; `0` uses everything |
| [`set_memory_pool`](../docs/functions/pycauset.set_memory_pool.md), [`get_memory_pool`](../docs/functions/pycauset.get_memory_pool.md) | 256 MiB | a loop slows down on allocation (`0` turns the pool off) |
| [`set_export_max_bytes`](../docs/functions/pycauset.set_export_max_bytes.md) | none (free RAM decides) | you want a ceiling on exports to NumPy |
| [`set_progress`](../docs/functions/pycauset.set_progress.md) | on | you do not want the progress line of long calls |
| [`set_num_threads`](../docs/functions/pycauset.set_num_threads.md) | all cores | the machine is shared |

`set_memory_threshold` and `set_memory_reserve` return the value now in effect;
`set_memory_pool`, `set_progress` and `set_io_trace` return the previous one. To leave 4 GiB to
the rest of the machine:

```pycon
>>> pc.set_memory_reserve(4 * 1024**3)
4294967296
```

Point the backing directory at a disk with room before you create anything large. A file made
before the change stays in the old directory, and a
[`PyCausetStorageWarning`](../docs/classes/core/pycauset.PyCausetWarning.md) says so.

## Matrices larger than RAM

Operations run directly on the storage, in RAM or in a file, and a result that does not fit in
RAM goes to a file. These work on matrices larger than RAM, at the speed of the disk:

- element-wise arithmetic, comparisons and casts;
- the usual reductions, such as [`pc.sum`](../docs/functions/pycauset.sum.md) and
  [`pc.norm`](../docs/functions/pycauset.norm.md), and row or column sums;
- matrix-vector and matrix-matrix products;
- the causal-set methods, such as `c.longest_chain()` and `c.myrheim_meyer_dimension()`
  ([[guides/Analyzing a Causal Set|Analyzing a Causal Set]]);
- the top `k` eigenvalues and eigenvectors, for example
  [`pc.eigvalsh(A, k=10)`](../docs/functions/pycauset.eigvalsh.md), which only need products with
  vectors;
- [`pc.save`](../docs/functions/pycauset.save.md) and [`pc.load`](../docs/functions/pycauset.load.md).

These need the whole matrix in memory, because they use the LAPACK library, which does not work
from files: [`pc.solve`](../docs/functions/pycauset.solve.md),
[`pc.inv`](../docs/functions/pycauset.inv.md), [`pc.det`](../docs/functions/pycauset.det.md),
[`pc.qr`](../docs/functions/pycauset.qr.md), [`pc.svd`](../docs/functions/pycauset.svd.md) and
the full spectrum from [`pc.eigh`](../docs/functions/pycauset.eigh.md) or
[`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md) (without `k`). For a spectrum of a matrix
larger than RAM, ask for the top `k`
([[guides/Linear Algebra Operations|Linear Algebra Operations]]).

### A causal set of a million elements

The code does not depend on the size. [`pc.causet`](../docs/functions/pycauset.causet.md)
sprinkles `n` events into a four-dimensional
[`MinkowskiDiamond`](../docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md), and
`c.C` is its causal matrix. At n = 2,000 it is in RAM:

```pycon
>>> c = pc.causet(2000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
>>> c.C.backing_file
':memory:'
>>> round(c.myrheim_meyer_dimension(), 1)
4.1
>>> len(c.longest_chain())
13
```

The causal matrix stores one bit per pair of events, so it takes about n(n-1)/16 bytes: 250 KB
here, 62.5 GB for n = 1,000,000. At that size the same lines make a file, and each operation
reads the file once per pass, so the disk sets the pace. The
[[guides/Performance Guide|Performance Guide]] has the timings.

## Temporary files

A temporary file is deleted when the last object using it goes (a matrix and its views share
one), so `del` a large intermediate and its disk space comes back. The file is unlinked as soon
as it is created, so the space is released when the process ends, even after a crash. (On FAT32
and exFAT the file stays visible and is removed at exit or at the next import.)

A new file reserves its disk space when it is made. When the disk has too little room, the call
raises `MemoryError` at once, naming the bytes it needs and the bytes free, and leaves no file
behind.

## Keeping the machine usable

PyCauset watches how much memory the operating system has left. When memory gets short, new
objects go to files, large files stop being cached in RAM, and PyCauset's kernels wait between
chunks until memory comes back. The machine slows to the speed of the disk instead of freezing,
and no value changes. The one setting that matters is the memory reserve above; the numbers
behind the rest are in [[internals/Out of Core|Out of Core]].

## Long calls

A call that runs longer than 5 seconds prints a progress line on stderr, and Ctrl-C stops it
([[guides/howto/Progress and Ctrl-C|Progress and Ctrl-C]]).
[`pc.set_progress(False)`](../docs/functions/pycauset.set_progress.md) turns the line off.

## NumPy exports need RAM

NumPy needs the whole array in RAM, where PyCauset can work from the file. So `np.asarray(M)`,
`np.array(M)` and [`pc.to_numpy(M)`](../docs/functions/pycauset.to_numpy.md) build a complete
array, wherever `M` lives ([[guides/Numpy Integration|NumPy Integration]]). An export that would
not fit in free RAM raises `MemoryError` instead of taking the machine down, and so does one
above the ceiling set with
[`pc.set_export_max_bytes`](../docs/functions/pycauset.set_export_max_bytes.md).
`pc.to_numpy(M, allow_huge=True)` skips the check.

## Writing into a matrix that has views

In NumPy, a transpose or a slice shares memory with the array, so writing into the array changes
it. A PyCauset view does not change: `V = M.T` or `W = 2 * M` keep the values they had when you
made them ([[guides/Differences from NumPy|Differences from NumPy]],
[[guides/Lazy Evaluation|Lazy Evaluation]]):

```pycon
>>> M = pc.zeros((3, 3))
>>> V = M.T
>>> M[0, 1] = 5.0
>>> V[1, 0]
0.0
```

To guarantee this, PyCauset copies `M` at the first write while a view shares its storage (in RAM,
or into a new temporary file of the same size); later writes go to the copy. A loop that takes a
slice and then writes each time copies the whole matrix each time, which is expensive for a large
matrix. Drop the view first (`del V`), or take a copy (`M[i:i+1, :].copy()` shares nothing).

## Several processes

Matrices, vectors and causal sets can be pickled, so `multiprocessing` and `copy.deepcopy` work:

```pycon
>>> import pickle
>>> pickle.loads(pickle.dumps(pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])))
DenseMatrix([[4., 1.],
             [2., 3.]], dtype=float64)
```

A pickle holds the values, so [`pc.save`](../docs/functions/pycauset.save.md) is the smaller
form for a large structured matrix. On Linux, a process started with `fork` shares the parent's
file-backed matrices, so there write only into matrices the worker made (`A.copy()` first), or
start workers with `spawn`.

## The memory pool

Fresh memory is slow to set up for the first write, so PyCauset keeps recently freed RAM
(256 MiB by default) for the next result, which keeps loops and parameter sweeps at a steady
speed. `pc.set_memory_pool(0)` turns the pool off. File-backed storage is not pooled.

## Seeing what a call did

[`pc.set_io_trace(True)`](../docs/functions/pycauset.set_io_trace.md) records, for each call,
where the operands were stored and which kernels ran;
[`pc.last_io_trace`](../docs/functions/pycauset.last_io_trace.md) returns the record. It is a
tool for finding out why a call was slow ([[guides/Performance Guide|Performance Guide]]).

## See also

- [[guides/Saving and Loading Data|Saving and Loading Data]]: files you keep
- [[guides/The PyCauset File Format|The PyCauset File Format]]: what a `.pycauset` file holds
- [[guides/Lazy Evaluation|Lazy Evaluation]]: results that are computed when read
- [[guides/Performance Guide|Performance Guide]]: threads and speed
- [[guides/Causal Sets|Causal Sets]]: how a causal matrix is stored
- [[internals/Out of Core|Out of Core]] and [[internals/Memory and Data|Memory and Data]]: how it works inside
