# Storage and Memory

PyCauset decides whether a matrix goes in RAM or in a file on disk, and every operation works the
same on either. This page shows how to see where a matrix is and how to steer that. Files you
want to keep are the subject of [[guides/Saving and Loading Data|Saving and Loading Data]].

## RAM or file

A new matrix or vector is placed once, when it is made. It goes to RAM while it fits the memory
budget: the free RAM less the memory reserve kept for the rest of the machine, less the working
memory of calls that are running. Otherwise it goes to a temporary file on disk, which it reads
and writes as if it were memory. A matrix below 1 MiB always stays in RAM. You do not have to do anything for this, and
every operation works the same either way, only slower from disk.

A matrix's [`backing_file`](../docs/classes/matrix/pycauset.MatrixBase.md) says where it is:
`':memory:'` for RAM, or the path of its file:

```pycon
>>> import pycauset as pc
>>> pc.zeros((100, 100)).backing_file
':memory:'
```

One object can be sent to a file when it is made: `storage="disk"` always puts it in a file,
and `max_in_ram_bytes` puts it in a file when it is larger than that many bytes. The
constructors [`pc.zeros`](../docs/functions/pycauset.zeros.md), `ones`, `empty`, `full`,
[`pc.matrix`](../docs/functions/pycauset.matrix.md) and [`pc.vector`](../docs/functions/pycauset.vector.md)
take them; for the others (`pc.symmetric`, `pc.causal_matrix`, ...) set a memory limit. Here an 8 MB
matrix goes to a file (the files go to the folder given to
[`pc.set_backing_dir`](../docs/functions/pycauset.set_backing_dir.md), here the current one):

```pycon
>>> folder = pc.set_backing_dir(".")
>>> big = pc.zeros((1000, 1000), max_in_ram_bytes=1_000_000)
>>> big.backing_file == ":memory:"
False
```

The file-backed matrix gives the same results as one in RAM. Exact operations (products, sums
and comparisons of integers and bools, and causal-set questions) give the same bits. Solving,
inverting and factoring (`solve`, `inv`, `det`, `lu`, `cholesky`, ...) cut a large matrix into
the same column slabs wherever it is stored, so they give the same bits too. The iterative
eigensolvers (`k=`) agree within their tolerance
([[guides/Linear Algebra Operations.md|Linear Algebra Operations]], "Size: what needs RAM").

On a machine shared with other work,
[`pc.set_memory_limit`](../docs/functions/pycauset.set_memory_limit.md) caps the memory PyCauset
holds: past the limit, new results go to files. There is no limit by default, and `None`
restores that.

A matrix stays where it was placed: PyCauset never moves an existing matrix to disk to make room,
so under memory pressure it is new results that go to files. A matrix opened with
[`pc.load`](../docs/functions/pycauset.load.md) is stored in the saved file itself
([[guides/Saving and Loading Data|Saving and Loading Data]]).

## Settings

| Setting | Default | Change it when |
|---|---|---|
| [`set_memory_limit`](../docs/functions/pycauset.set_memory_limit.md), [`get_memory_limit`](../docs/functions/pycauset.get_memory_limit.md) | none (free RAM less the reserve decides) | the machine is shared and PyCauset should hold no more than a set amount. `None` restores the default |
| [`set_backing_dir`](../docs/functions/pycauset.set_backing_dir.md) | `.pycauset/` in the working directory at import | the disk there has too little room. Call it right after import |
| [`set_memory_reserve`](../docs/functions/pycauset.set_memory_reserve.md), [`get_memory_reserve`](../docs/functions/pycauset.get_memory_reserve.md) | 10% of RAM, at most 2 GiB | other programs need more RAM while PyCauset works; `0` uses everything |
| [`set_memory_pool`](../docs/functions/pycauset.set_memory_pool.md), [`get_memory_pool`](../docs/functions/pycauset.get_memory_pool.md) | 256 MiB | a loop slows down on allocation (`0` turns the pool off) |
| [`set_export_max_bytes`](../docs/functions/pycauset.set_export_max_bytes.md) | none (free RAM decides) | you want a ceiling on exports to NumPy |
| [`set_progress`](../docs/functions/pycauset.set_progress.md) | on | you do not want the progress line of long calls |
| [`set_num_threads`](../docs/functions/pycauset.set_num_threads.md) | all cores | the machine is shared |

To leave 4 GiB of RAM to the rest of the machine:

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
- [`pc.solve`](../docs/functions/pycauset.solve.md), [`pc.inv`](../docs/functions/pycauset.inv.md),
  [`pc.det`](../docs/functions/pycauset.det.md), `slogdet`, [`pc.lu`](../docs/functions/pycauset.lu.md),
  `lu_factor` and [`pc.cholesky`](../docs/functions/pycauset.cholesky.md): a matrix whose factor is
  over about 256 MiB is factored a few column slabs at a time, with about 400 MB of RAM, and the
  factor goes to a file when it does not fit. A smaller one is factored whole in RAM;
- [`pc.save`](../docs/functions/pycauset.save.md) and [`pc.load`](../docs/functions/pycauset.load.md)
  (with `attrs=`, your own notes in the file; [`pc.info`](../docs/functions/pycauset.info.md) reads them and the
  settings a file was saved under).

These need a copy of the whole matrix in RAM: [`pc.qr`](../docs/functions/pycauset.qr.md),
[`pc.lstsq`](../docs/functions/pycauset.lstsq.md), [`pc.svd`](../docs/functions/pycauset.svd.md),
the matrix functions (`expm`, `sqrtm`, `logm`) and the full spectrum from
[`pc.eigh`](../docs/functions/pycauset.eigh.md) or
[`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md) (without `k`). For a spectrum of a matrix
larger than RAM, ask for the top `k`
([[guides/Linear Algebra Operations|Linear Algebra Operations]]).

### The same code at any size

A causal set shows this well, since its causal matrix grows as the square of its size: one bit
per pair of events, about n(n-1)/16 bytes, 250 KB for 2,000 events and 62.5 GB for a million.
At 2,000 events it is in RAM:

```pycon
>>> c = pc.spacetime.MinkowskiDiamond(4).sprinkle(2000, seed=1)
>>> c.C.backing_file
':memory:'
>>> len(c.longest_chain())
12
```

At a million events the same lines put the matrix in a file, and each method reads the file
once per pass, so the disk sets the pace. The [[guides/Performance Guide|Performance Guide]]
has the timings.

## Temporary files

A temporary file is deleted when the last object using it goes (a matrix and its views share
one), so `del` a large intermediate and its disk space comes back. If the process ends, even
in a crash, the space is released too.

A new file reserves its disk space when it is made. When the disk has too little room, the call
raises `MemoryError` at once, naming the bytes it needs and the bytes free, and leaves no file
behind. PyCauset keeps 5% of the disk (at most 10 GiB) free for the rest of the machine, so a file
is refused once it would eat into that.

## Keeping the machine usable

When the machine runs short of memory, PyCauset puts new results in files and slows down to
the speed of the disk rather than letting the machine freeze. No value changes. The memory reserve, above, is the setting for this.

## Long calls

A call that runs longer than 5 seconds prints a progress line on stderr, and Ctrl-C stops it
([[guides/howto/Progress and Ctrl-C|Progress and Ctrl-C]]).
[`pc.set_progress(False)`](../docs/functions/pycauset.set_progress.md) turns the line off.

## NumPy exports need RAM

NumPy needs the whole array in RAM, so `np.asarray(M)` of a matrix kept in a file builds a full
copy in memory. An export that would not fit raises `MemoryError` instead; it never becomes an
array on a temporary file. To use such a matrix in NumPy, write a `.npy` file, which NumPy opens
without reading it whole:

```python
import numpy as np

M = pc.matrix(np.random.default_rng(0).random((1000, 1000)))
pc.save(M, "m.pycauset")
pc.convert_file("m.pycauset", "m.npy")
a = np.load("m.npy", mmap_mode="r")
```

[[guides/Numpy Integration|NumPy Integration]] has the details.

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

To keep `V` unchanged, the first write to `M` while `V` exists copies `M`; later writes go to
the copy. For a large matrix, avoid a loop that takes a slice and then writes into the matrix on every pass: each write would copy the whole matrix. Drop the view first (`del V`), or
copy the small slice instead (`M[i:i+1, :].copy()`).

## Several processes

Matrices, vectors and causal sets can be pickled, so `multiprocessing` and `copy.deepcopy` work:

```pycon
>>> import pickle
>>> pickle.loads(pickle.dumps(pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])))
DenseMatrix([[4., 1.],
             [2., 3.]], dtype=float64)
```

A pickle holds the storage as it is stored, the size of the saved file: a diagonal matrix
pickles its diagonal, a causal matrix its bits, and the lazy Pauli-Jordan operator
`c.pauli_jordan()` its causal matrix's bits. With pickle protocol 5 the storage is passed out of
band, without a copy. On Linux, workers started with `fork` see the parent's matrices as NumPy's
do: each process's writes are its own, whether the matrix is in RAM or in a file. A write in the
worker changes the worker's matrix only, and the parent's writes after the fork do not reach the
workers, which keep the values they had at the fork. A file-backed matrix is copied at the first
write into it after a fork, in the worker or in the parent (placed as a new matrix is: in RAM if
it fits), so that write costs one pass over the matrix, once per fork; reads copy nothing. The
parent pays it even when no worker maps the file any more (after a `fork` pool is closed): for a
matrix of many GB, write in place before forking, or start workers with `spawn`. A
`subprocess.run` forks nothing that counts (it starts the program without fork handlers).

## Seeing what a call did

[`pc.set_io_trace(True)`](../docs/functions/pycauset.set_io_trace.md) records, for each call
of a linear-algebra or bitwise function (not reductions, element-wise functions, `save` or
`load`), where the operands were stored and which kernels ran;
[`pc.last_io_trace`](../docs/functions/pycauset.last_io_trace.md) returns the record. It is a
tool for finding out why a call was slow ([[guides/Performance Guide|Performance Guide]]).

## See also

- [[guides/Saving and Loading Data|Saving and Loading Data]]: files you keep
- [[guides/The PyCauset File Format|The PyCauset File Format]]: what a `.pycauset` file holds
- [[guides/Lazy Evaluation|Lazy Evaluation]]: results that are computed when read
- [[guides/Performance Guide|Performance Guide]]: threads and speed
- [[guides/Causal Sets|Causal Sets]]: how a causal matrix is stored
- [[internals/Out of Core|Out of Core]] and [[internals/Memory and Data|Memory and Data]]: how it works inside, for developers
