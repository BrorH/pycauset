# Storage and Memory

A causal set of a million elements has about 5 x 10^11 possible relations. As bits that is a
62.5 GB matrix; as NumPy float64 it would be 8 TB. Neither fits in the RAM of a workstation,
and PyCauset treats that as a normal day: a matrix that does not fit in RAM lives in a
memory-mapped file, and the operations run on the file.

This page explains where a matrix lives, how to steer that, what keeps the machine usable while
a 60 GB file streams through it, and what to expect at n = 10^6. Saving matrices you want to
keep is a separate topic: [[guides/Saving and Loading Data|Saving and Loading Data]].

## RAM or file: decided when a matrix is made

Every new matrix or vector is placed once, at the moment it is created:

```mermaid
flowchart LR
    new["new matrix or vector<br/>(a result, zeros, a sprinkle, ...)"] --> q1{"bytes <= memory threshold?<br/>(1 GiB by default)"}
    q1 -- no --> file["temporary memory-mapped file<br/>in the backing directory"]
    q1 -- yes --> q2{"fits in free RAM<br/>minus the memory reserve?"}
    q2 -- yes --> ram["RAM"]
    q2 -- no --> file
```

An object stays where it was placed. PyCauset never moves an existing matrix to disk to make
room (an operation in progress may be reading its memory), so under memory pressure it is the
new results that go to files. (Objects below 1 MiB stay in RAM even when free RAM is below the
reserve: a file would free next to nothing and cost milliseconds to create and remove.)

You can see the placement on the object. `backing_file` is `":memory:"` for RAM, or the path of
the file:

```python
import os
import tempfile
from pathlib import Path

import pycauset as pc

tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
d = Path(tmp.name)
pc.set_backing_dir(d / "scratch")            # where temporary files go

small = pc.zeros((100, 100))
print(small.backing_file)                    # :memory:

pc.set_memory_threshold(1024 * 1024)         # 1 MiB: anything larger goes to a file
big = pc.zeros((1000, 1000))                 # 8 MB of float64
print(Path(big.backing_file).name)           # dense_float_<pid>_0.pycauset-tmp (the pid varies)
print(big.is_temporary)                      # True: deleted with the object
pc.set_memory_threshold(None)                # back to the default (1 GiB)
```

Nothing else changes for a file-backed matrix. Indexing, arithmetic, products, printing and
saving work the same; the operating system pages the data in and out as the kernels touch it.
The results are the same bits as in RAM.

A matrix opened with `pc.load` is a third case: its storage is the saved file itself, mapped
copy-on-write (see [[guides/Saving and Loading Data|Saving and Loading Data]]).

## The knobs

Each function has its own page in the [[docs/index|API Reference]].

| Setting | Default | What it does |
|---|---|---|
| `set_memory_threshold` / `get_memory_threshold` | 1 GiB | objects above it go to files. `set_` returns the threshold now in effect; `None` restores the default |
| `set_backing_dir` | `.pycauset/` in the working directory at import | where temporary files go. Call it once, right after import |
| `set_memory_reserve` / `get_memory_reserve` | 10% of the RAM the process may use, at most 2 GiB | RAM PyCauset leaves free for the rest of the machine; `0` uses everything |
| `set_memory_pool` / `get_memory_pool` | 256 MiB | freed RAM kept for the next result (below). `set_` returns the previous limit |
| `set_export_max_bytes` | none (free RAM decides) | the largest export to NumPy |
| `set_progress` | on | the progress line of long calls |
| `set_num_threads` | all cores | the thread budget of the engine and OpenBLAS |

```python
print(pc.get_memory_threshold())             # 1073741824
reserve = pc.get_memory_reserve()            # machine-dependent, at most 2 GiB
pc.set_memory_reserve(4 * 1024**3)           # leave 4 GiB to the rest of the machine
pc.set_memory_reserve(None)                  # back to the default
```

Point the backing directory at a disk with room before you create anything large. A file made
before the change stays in the old directory (a `PyCausetStorageWarning` says so).

## Temporary files

A temporary file is named `<kind>_<pid>_<n>.pycauset-tmp` and belongs to its storage: it is
deleted when the last object using it goes (a matrix and its views share one). `del` a large
intermediate and its disk space comes back.

On a normal file system (NTFS on Windows, any Linux file system) the file's name leaves the
directory as soon as the file is made. The data stays reachable through its mapping, and
`A.backing_file` still names it, but a listing of the directory shows nothing, and the space
is freed when the process ends however it ends, a killed run included. On FAT32 or exFAT the file
stays visible while it is used. Either way PyCauset sweeps the backing directory (not its
subdirectories) for leftover files of exactly that name form: at import and at
`set_backing_dir` (files of earlier runs that crashed), and at interpreter exit. Files of
processes still running are left alone (the pid is in the name), so several processes can share
one backing directory.

```python
print(os.listdir(d / "scratch"))             # []: big's file has no name in the directory
del big                                      # its disk space is released
```

A new file reserves its disk space when it is made. When the disk has too little room, the call
raises `MemoryError` at once, naming the bytes it needs and the bytes free, and leaves no file
behind. On Windows, a deleted result's pages are written out by a background thread, so the free
space shows up a few seconds later (about 6 s for a 6.7 GB result; up to about 50 s for a
sprinkled causal matrix of 1.3 GB); a new file that needs that space waits for it.

## Keeping the machine usable

The memory reserve is the floor of PyCauset's headroom, not all of it. PyCauset also follows
the operating system's own measure of memory pressure (on Linux, PSI: how much of the time
programs wait for memory; on Windows, its low-memory notification) and the amount of data
written to mapped files but not yet to disk. Without a setting:

- **Unwritten data stays small.** While a result is written into a file, PyCauset writes its
  pages to disk as it goes and keeps about two seconds of the disk's writing unwritten (at least
  256 MB, at most 1/16 of the RAM; 64 MB while memory is short). Written pages are released.
- **When memory gets short, PyCauset gives way.** New objects go to files (only objects up to
  64 MB still go to RAM), and the part of a large file it keeps in memory between passes (the
  resident part, below) is halved, then released.
- **It pauses while it is what grows.** When memory is short and PyCauset's own memory is what
  grows, its kernels wait between chunks until memory comes back. If another program holds the
  memory, PyCauset carries on at the minimum and pauses again as soon as it grows. Ctrl-C ends a
  pause.

The machine then slows to the disk's speed instead of freezing. Measured on a 16 GB Linux machine
(a sprinkle into a 24 GB file, then a scan): PyCauset's share of the memory stayed under 0.3 GB,
programs waited for memory under 2% of the time, and a 16-32 MB allocation by another program
took under 0.25 s throughout. None of this changes a value.

**Repeated passes.** An eigensolver or any loop that scans a file larger than RAM again and
again would find nothing of the previous pass in memory. On Windows each file mapping therefore
keeps its first part in memory (as much as fits beside the reserve, while memory allows), and
every pass reads only the rest from disk: 15.8 of the 62.5 GB on a 32 GB machine, 26 s a pass
instead of 36 ([[internals/Out of Core|Out of Core]]).

## What works past RAM

Operations run directly on the storage, mapped or not, and a result that does not fit in RAM
goes to a file. So these work on matrices larger than RAM, at the speed of the disk:

- element-wise arithmetic, comparisons, bitwise operations, casts;
- reductions (`sum`, `trace`, `max`, `norm` of the Frobenius kind) and row or column sums;
- matrix-vector products, matrix products, `C @ C` of a causal matrix;
- the causal-set operations (sprinkling, relation counts, past and future sizes, longest chain,
  layers, intervals, the Myrheim-Meyer dimension);
- the top-k eigenvalues and eigenvectors: `eigvalsh(A, k=10)`, `eigh(A, k=10)`, `eig`,
  `eigvals` with `k`, `eigvals_arnoldi`, which only take products with vectors;
- `save` and `load`.

Factorizations and whole-spectrum problems copy the matrix into RAM, because LAPACK needs it
there: `solve`, `inv`, `det`, `slogdet`, `lu`, `qr`, `cholesky`, `svd`, and `eigh` /
`eigvalsh` / `eig` / `eigvals` without `k`. Exports to NumPy need RAM too. For a spectrum past
RAM, ask for the top `k` ([[guides/Linear Algebra Operations|Linear Algebra Operations]]).

### What happens at n = 10^6

This is the run behind the numbers in BENCHMARKS.md ("Bigger than RAM"): a 4D causal set of a
million elements on a Windows PC with 32 GB of RAM and an NVMe drive. The causal matrix is a
62.5 GB file, twice the RAM. Each operation after the sprinkle reads the whole file; the
counting and chain operations hold under 1.3 GB of the process's own memory, and the
eigensolver adds its basis vectors (about 1 GB at this n):

![Seconds per operation for a causal set of 10^6 elements from a 62.5 GB file](../docs/assets/figures/out_of_core_1e6.png)

The code is the same as at any size. Here it runs at n = 2,000; the benchmark set `n` to
1,000,000 and the backing directory to a scratch disk with 70 GB free:

```python
c = pc.causet(2000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
print(c.C.backing_file)                      # :memory: here; a 62.5 GB file at 10**6
print(round(c.myrheim_meyer_dimension(), 1))  # 4.1
print(len(c.longest_chain()))                # 13
```

The disk sets the pace: 2.1-2.5 GB/s for these scans on that drive. A drive without a heatsink
can slow itself down after a few minutes of full-speed reading; the top-10 eigenvalue run takes
15 passes and is the one that notices.

## Long calls: progress and Ctrl-C

Any operation that runs longer than 5 seconds draws one line on stderr, rewritten in place twice
a second and erased when the operation ends:

```
pycauset eigenvalues          [#########-----------]  44%  1 min 05 s spent, ~1 min 21 s left
```

An operation of several stages names the stage, each with its own bar:

```
pycauset save: computing a lazy result  [#########-----------]  45%  4 s spent, ~5 s left
pycauset save: writing                  [####----------------]  21%  9 s spent, ~31 s left
```

The share comes from the loop running at the time (rows, blocks or panels done) or, for one
LAPACK call, from an estimate of its work over this machine's speed, learned from earlier calls.
Where no estimate exists (an iterative eigensolver that cannot tell how far it is) the bar shows
a moving block and `time left unknown`. `pc.set_progress(False)` turns the line off.

**Ctrl-C** stops any long call with `KeyboardInterrupt`, and its temporary results are deleted.
The engine works on a thread of its own while the Python thread watches it, so the interrupt is
seen within about a second: on a 20-thread machine a dense `A @ B` (n = 11,000), `solve`, `det`
and `inv` stopped within 0.5-1.3 s. A few LAPACK routines cannot be stopped inside (the ones
behind `eigh`, `eigvalsh`, `eig`, `eigvals`, `svd` and what uses it, `qr`, `lstsq`, `cholesky`).
For those Ctrl-C prints at once when the current step will end, for example
`pycauset eigenvalues: stopping (Ctrl-C) when its current BLAS / LAPACK step ends, in about 25 s`,
and the `KeyboardInterrupt` follows then.

## Writing into a matrix that has views

Views are values: `V = M.T` or `W = 2 * M` must not change when you write into `M`. While any
view, slice or lazy result shares `M`'s storage, the first write into `M` therefore moves `M` to
a full copy of its storage (in RAM, or a new temporary file of the same size for a file-backed
`M`); later writes go to that copy.

```python
M = pc.zeros((3, 3))
V = M.T
M[0, 1] = 5.0
print(V[1, 0], M[0, 1])                      # 0.0 5.0
```

A loop that takes a slice and then writes each time copies the whole matrix each time. Drop the
view first (`del V`), or take a copy (`M[i:i+1, :].copy()` shares nothing).

## Several processes

**Pickling** (multiprocessing, joblib, `copy.deepcopy`) works for matrices, vectors and causal
sets. A pickle carries the values and the class, and is rebuilt in RAM or a temporary file by the
usual rule on the other side. A bool matrix is pickled as packed bits; other structured classes
as their dense values, so `pc.save` is the smaller form for large structured matrices. A pickle
has no checksum.

```python
import pickle

C = pc.causal_matrix(1000, seed=1)
C2 = pickle.loads(pickle.dumps(C))
print(type(C2).__name__, C2.dtype, pc.sum(C2) == pc.sum(C))  # TriangularMatrix bool True
```

**Forking** (`multiprocessing`'s `fork` start method on Linux): a child inherits the parent's
objects. One in RAM is the child's own copy, but a file-backed one maps the same file, so the
child's writes into it show in the parent. In a forked worker, write only into objects the worker
made (`A.copy()` first), or use the `spawn` start method, which sends copies. A fork while another
thread is inside a PyCauset call waits for that thread's BLAS or LAPACK call to finish, and a
forked child never deletes its parent's temporary files.

## The memory pool

A new result's storage is fresh memory, and the operating system sets up each 4 KB page on its
first write: for an 8 MB result that takes about as long as the arithmetic, and the same call can
vary 2-5x depending on whether the C library happened to reuse memory. PyCauset keeps freed RAM
blocks of at least 128 KiB in a pool and hands the most recent block of the right size to the
next result, so loops and parameter sweeps run at a steady speed (`A + B` of two 2048 x 2048
float64 matrices: 4-5 ms without the pool, 1.4-1.9 ms with it). The pool holds at most its limit,
dropping the oldest blocks first, and never a block larger than half the limit, so a very large
matrix's memory goes back to the system when it is freed. File-backed storage is not pooled.

```python
before = pc.set_memory_pool(1024**3)         # keep up to 1 GiB of freed storage
print(before)                                # 268435456 (the default, 256 MiB)
print(sorted(pc.get_memory_pool()))          # ['held', 'limit']
pc.set_memory_pool(before)
```

## Seeing what a call did

`pc.set_io_trace(True)` records, for each `pycauset.<op>(...)` call, the operands' shape, dtype
and storage (`"memory"`, `"file"`, `"temp"`, or `"pending"` for a lazy product not computed yet)
and the kernels the engine ran. It is off by default (it costs about 2 microseconds a call).

```python
A = pc.matrix([ [4.0, 1.0], [1.0, 3.0] ])
before = pc.set_io_trace(True)
pc.det(A)
t = pc.last_io_trace("determinant")
print(t["operands"][0]["storage"], t["kernels"])   # memory ['cpu.det.lu']
pc.set_io_trace(before)
```

On a file-backed operand of the explicit-read route the kernels list says how the file was read
(`io.explicit`, or `io.mapped: <reason>`; [[internals/Out of Core|Out of Core]]).

## NumPy exports need RAM

`np.asarray(M)`, `np.array(M)` and `pc.to_numpy(M)` build a complete NumPy array in RAM, wherever
`M` lives. An export that would not fit in free RAM raises `MemoryError` instead of taking the
machine down, as does one above the ceiling you set with `pc.set_export_max_bytes(n)`.
`pc.to_numpy(M, allow_huge=True)` skips the check when you mean it. Work inside PyCauset where
you can: it streams; NumPy cannot ([[guides/Numpy Integration|NumPy Integration]]).

```python
pc.set_export_max_bytes(1000)                # a tiny ceiling, to show the guard
try:
    pc.to_numpy(pc.zeros((100, 100)))        # 80,000 bytes
except MemoryError:
    print("refused")                         # refused
pc.set_export_max_bytes(None)
```

## See also

- [[guides/Saving and Loading Data|Saving and Loading Data]]: files you keep
- [[guides/The PyCauset File Format|The PyCauset File Format]]: what a `.pycauset` file holds
- [[guides/Lazy Evaluation|Lazy Evaluation]]: results that are computed when read
- [[guides/Performance Guide|Performance Guide]]: threads and speed
- [[guides/Causal Sets|Causal Sets]]: why the bit matrix is 1/64 of float64
- [[docs/functions/pycauset.set_memory_threshold.md|pycauset.set_memory_threshold]]
- [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]]
- [[internals/Out of Core|Out of Core]] and [[internals/Memory and Data|Memory and Data]]: how it works inside
