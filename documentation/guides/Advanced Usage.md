# Advanced Usage and Tuning

PyCauset needs no settings: it picks RAM or a file for each matrix, uses every core, and keeps
part of the RAM free for the rest of the machine. This page lists the settings for when you want
to steer it: a scratch disk for large files, a thread budget on a shared machine, a quiet
progress line in a batch job, a trace of what the engine did. Each one is a function in
`pycauset`, and the sections below follow the order of this table.

| setting | default | functions |
|---|---|---|
| backing directory: where files of objects that do not fit in RAM go | `.pycauset` in the working directory, made at the first file | [`set_backing_dir`](../docs/functions/pycauset.set_backing_dir.md) |
| memory reserve: RAM left free for the machine | 10% of the RAM, at most 2 GiB | [`set_memory_reserve`](../docs/functions/pycauset.set_memory_reserve.md), [`get_memory_reserve`](../docs/functions/pycauset.get_memory_reserve.md) |
| memory limit: the most memory PyCauset holds | none | [`set_memory_limit`](../docs/functions/pycauset.set_memory_limit.md), [`get_memory_limit`](../docs/functions/pycauset.get_memory_limit.md) |
| threads (PyCauset's pool and OpenBLAS) | the CPUs this process may use | [`set_num_threads`](../docs/functions/pycauset.set_num_threads.md), [`get_num_threads`](../docs/functions/pycauset.get_num_threads.md) |
| progress line of long calls | on, after 5 seconds | [`set_progress`](../docs/functions/pycauset.set_progress.md) |
| largest export to NumPy | none (only free RAM) | [`set_export_max_bytes`](../docs/functions/pycauset.set_export_max_bytes.md) |
| how bool matrices print | 1 / 0 | [`set_bool_print`](../docs/functions/pycauset.set_bool_print.md), [`get_bool_print`](../docs/functions/pycauset.get_bool_print.md) |
| IO trace of each call | off | [`set_io_trace`](../docs/functions/pycauset.set_io_trace.md), [`last_io_trace`](../docs/functions/pycauset.last_io_trace.md), [`clear_io_traces`](../docs/functions/pycauset.clear_io_traces.md) |
| a log line per heavy call | off | [`pc.debug_mode = True`](../docs/parameters/pycauset.debug_mode.md) |

## Backing directory

A new object lives in RAM while it fits: the free RAM less the memory reserve, less the working
memory of running calls, and within the memory limit if one is set. One that does not fit lives
in a file in the backing directory, and works the same, so it can be larger than RAM. Its
`backing_file` attribute names the file, and is `':memory:'` for an object in RAM.

Set the backing directory once, right after import and before you create anything large, to a
folder on a disk with room. Here `storage="disk"` sends a 2 MB matrix to a file:

<!-- A temporary folder stands in for the disk with room. -->
<!--
```python
import os
import tempfile

import pycauset as pc

my_folder = tempfile.mkdtemp()
```
-->

```pycon
>>> folder = pc.set_backing_dir(my_folder)
>>> M = pc.zeros((500, 500), storage="disk")
>>> M.backing_file == ":memory:"
False
```

The file is deleted when the last object using it goes, and the files left in a backing directory
are removed at exit (or, after a crash, at the next import). The default directory, `.pycauset`
in the working directory, is made at the first file and stays, empty. To keep a matrix, save it with
[`pc.save`](../docs/functions/pycauset.save.md)
([[guides/Saving and Loading Data|Saving and Loading Data]]).

`backing_file` is the name the file was made under. On Linux the name leaves the directory as
soon as the file is made (the file lives on while an object uses it), which is why a killed
process leaves nothing behind, so you will not see the file with `ls`. Its disk space comes back
when the last object using it goes.

A file is refused before it is made, with a `MemoryError` naming the bytes, when it would leave
less than 5% of the disk (at most 10 GiB) free for the rest of the machine.

## Memory reserve

The reserve is RAM PyCauset leaves free for everything else on the machine: new objects go to
files when the rest of RAM cannot hold them. Raise it on a machine you share with other
programs. Results never depend on it.

```pycon
>>> pc.set_memory_reserve(4 * 1024**3)
4294967296
>>> pc.get_memory_reserve()
4294967296
>>> default = pc.set_memory_reserve(None)
```

## Memory limit

On a machine you share, the memory limit caps what PyCauset holds: new objects go to files once
its private memory would pass the limit, and kernels take smaller working buffers. Objects
already made stay where they are, and results never depend on it. There is none by default
(`PYCAUSET_MEMORY_LIMIT`, in bytes or with K, M, G or T, sets one at import), and `None`
restores the one in effect at import:

```pycon
>>> pc.set_memory_limit(8 * 1024**3)
8589934592
>>> pc.get_memory_limit()
8589934592
>>> pc.set_memory_limit(None)
```

[[guides/Storage and Memory|Storage and Memory]] explains how the reserve, the limit and the
operating system's memory pressure decide where an object lives.

## Threads

```pycon
>>> before = pc.get_num_threads()
>>> pc.set_num_threads(4)
>>> pc.get_num_threads()
4
>>> pc.set_num_threads(before)
```

The one setting caps both PyCauset's own kernels and OpenBLAS (for OpenBLAS, at the physical
cores). Asking for more threads than the machine has warns and adds nothing. The default comes
from the environment, when it is set there:

| environment variable | effect |
|---|---|
| `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` | the default thread count (one per rank in an MPI or Slurm job) |
| `OPENBLAS_THREAD_TIMEOUT` | how long BLAS threads spin after a call (NumPy's too); `import pycauset` sets it to 18 |

[[guides/Performance Guide|Performance Guide]], "Threads", says why.

### Using PyCauset from several Python threads

Engine calls let other Python threads run while they compute: factorisations, eigensolvers
and products (`solve`, `inv`, [`pc.det`](../docs/functions/pycauset.det.md), `eig`, `svd`, `@`, ...)
from about 64 x 64, element-wise operations and reductions (`+`, `sum`, ...) from about 128 x 128.
Each call uses every core by default, so factorisations, eigensolvers and products from several
Python threads take turns: they take as long together as one after another (not longer), and a
call gives the same bits whatever else runs. Small calls (below about 256 x 256) take no turn, so
they never wait behind a long one. To compute several at once, give each call one thread
with `pc.set_num_threads(1)`: then they run side by side (four `det` of 600 x 600 on a 4-core
machine: about 2.9x sooner than with the default threads). Four determinants of 600 x 600 on four
threads:

```pycon
>>> from concurrent.futures import ThreadPoolExecutor
>>> before = pc.get_num_threads()
>>> pc.set_num_threads(1)
>>> mats = [pc.ones((600, 600)) + pc.identity(600) for _ in range(4)]
>>> with ThreadPoolExecutor(4) as pool:
...     dets = list(pool.map(pc.det, mats))
>>> [round(d) for d in dets]
[601, 601, 601, 601]
>>> pc.set_num_threads(before)
```

Different objects can be used from different threads, and one object can be read by several
threads at once. Do not write to or close an object while another thread computes with it.

## Progress line

An operation that runs longer than 5 seconds draws one progress line on the error stream (the
operation, its stage, a bar, the time spent and left) and erases it when done.
[`pc.set_progress`](../docs/functions/pycauset.set_progress.md) turns it off, for a batch job whose
logs should stay clean, and returns the previous setting:

```pycon
>>> previous = pc.set_progress(False)
>>> pc.set_progress(previous)
False
```

[[guides/Storage and Memory|Storage and Memory]], "Long calls", shows the line and what Ctrl-C
can interrupt.

## Exports to NumPy

`np.asarray(A)` copies the matrix into RAM. Without a ceiling an export fails only when the
array would not fit in free RAM. A ceiling stops an accidental export of a huge file-backed
matrix before it starts. Here it is lowered to 1000 bytes only to show the error:

```pycon
>>> import numpy as np
>>> pc.set_export_max_bytes(1000)
>>> np.asarray(pc.zeros((100, 100)))
Traceback (most recent call last):
  ...
MemoryError: Export to NumPy (80000 bytes) exceeds the set_export_max_bytes ceiling (1000 bytes). Pass allow_huge=True to pycauset.to_numpy(...) to export anyway
>>> pc.set_export_max_bytes(None)
```

[`pc.to_numpy(A, allow_huge=True)`](../docs/functions/pycauset.to_numpy.md) skips the check for
one call ([[guides/Numpy Integration|Numpy Integration]]).

## How bool matrices print

By default a bool matrix prints as 1 and 0, which is hard to scan once it has more than a few
dozen columns.
[`pc.set_bool_print("blocks")`](../docs/functions/pycauset.set_bool_print.md) prints a grid of
filled and empty cells instead (`"██"` and `"· "`, or the text you give as `one` and `zero`).
Here the matrix is the 0/1 matrix of a small causal set, `C[i, j]` is 1 when event `i` comes
before event `j`:

```pycon
>>> C = pc.spacetime.MinkowskiDiamond(2).sprinkle(6, seed=9).C
>>> print(C)
[[0 1 1 0 1 1]
 [0 0 1 0 1 1]
 [0 0 0 0 1 1]
 [0 0 0 0 0 1]
 [0 0 0 0 0 0]
 [0 0 0 0 0 0]]
>>> previous = pc.set_bool_print("blocks", one="#", zero=".")
>>> print(C)
.##.##
..#.##
....##
.....#
......
......
```

[`pc.set_bool_print(**previous)`](../docs/functions/pycauset.set_bool_print.md) puts the earlier setting back.

<!--
```python
pc.set_bool_print(**previous)
```
-->

## IO traces

When a call is slower than you expect, a trace tells you whether it ran from a file and which
routine did the work. [`pc.set_io_trace(True)`](../docs/functions/pycauset.set_io_trace.md)
records each call of the linear-algebra functions (`pc.matmul`, `pc.dot`, `solve`, `inv`, `det`,
the decompositions, eigensolvers and norms, `trace`) and of the bitwise functions: where each
operand was stored (`"memory"`, `"file"` for a saved file, `"temp"` for a temporary file,
`"pending"` for a product not computed yet) and the name of the routine that did the work.
Reductions (`pc.sum`, `pc.max`, ...), element-wise functions, `kron`, `expm`, `save` and `load`
are not traced, and neither are the operators, so to trace a product write [`pc.matmul(A, B)`](../docs/functions/pycauset.matmul.md), the same
product as `A.dot(B)`.

[`pc.last_io_trace("matmul")`](../docs/functions/pycauset.last_io_trace.md) returns the most
recent record of that operation, [`pc.last_io_trace()`](../docs/functions/pycauset.last_io_trace.md) the most recent of any. Here a small matrix is put in a file with `storage="disk"`, and the trace
confirms that the product read it from there:

```pycon
>>> F = pc.zeros((500, 500), storage="disk")
>>> previous = pc.set_io_trace(True)
>>> y = pc.matmul(F, pc.ones(500))
>>> trace = pc.last_io_trace("matmul")
>>> [op["storage"] for op in trace["operands"]]
['temp', 'memory']
>>> trace["kernels"]
['io.mapped: fits in memory', 'cpu.matvec.gemv']
```

<!--
```python
pc.set_io_trace(previous)
pc.clear_io_traces()
del F, y
```
-->

`'io.mapped: fits in memory'` is the file's read route: it fits in memory, so it is read through the mapping, not with explicit reads. `'cpu.matvec.gemv'` is a matrix-vector product on the CPU. A trace of [`pc.matmul(A.dot(B), x)`](../docs/functions/pycauset.matmul.md)
shows two of them and no matrix product, which is how you can check that a chain was evaluated
from the right ([[guides/Lazy Evaluation|Lazy Evaluation]]).

## Debug log

With [`pc.debug_mode = True`](../docs/parameters/pycauset.debug_mode.md), each [`pc.matmul`](../docs/functions/pycauset.matmul.md),
`inv`, `solve`, `save` and `load` call writes a line to the error stream naming each
operand's class, shape, dtype and storage (`DenseMatrix 2x2 float64 RAM`) and one with the time
taken (`[pycauset] matmul: 0.000s`). Every call, operators included, also writes a `kernel:` line
for each routine it chose ([`debug_mode`](../docs/parameters/pycauset.debug_mode.md)).

## Warnings

PyCauset warns, and never fails, when it does something you may not have expected:

| warning | for example |
|---|---|
| `PyCausetDTypeWarning` | `float32` with `float64` computed in `float32` |
| `PyCausetLinAlgWarning` | a linear-algebra result that may be inaccurate (`sqrtm` of a singular matrix) |
| `PyCausetOverflowRiskWarning` | a NumPy array assigned into an integer matrix, cast from a float or a wider integer (values may not fit) |
| `PyCausetPerformanceWarning` | a plot that draws a sample of a large set |
| `PyCausetStorageWarning` | objects left in an old backing directory |

All are subclasses of [`pc.PyCausetWarning`](../docs/classes/core/pycauset.PyCausetWarning.md),
itself a `UserWarning`, so Python's
[`warnings`](https://docs.python.org/3/library/warnings.html) module silences them or turns them
into errors, as one group or by kind:

```pycon
>>> import warnings
>>> warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
>>> warnings.simplefilter("error", pc.PyCausetWarning)
>>> warnings.resetwarnings()
```

## See also

- [[guides/Storage and Memory|Storage and Memory]]
- [[guides/Performance Guide|Performance Guide]]
- [[guides/Lazy Evaluation|Lazy Evaluation]]
- [[docs/functions/pycauset.set_memory_limit.md|pycauset.set_memory_limit]]
- [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]]
- [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]
- [[docs/functions/pycauset.set_num_threads.md|pycauset.set_num_threads]]
- [[docs/functions/pycauset.last_io_trace.md|pycauset.last_io_trace]]
- [[docs/parameters/pycauset.debug_mode.md|pycauset.debug_mode]]
