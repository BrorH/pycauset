# Advanced Usage and Tuning

PyCauset needs no settings: it picks RAM or a file for each matrix, uses every core, and keeps
part of the RAM free for the rest of the machine. This page lists the settings for when you want
to steer it: a scratch disk for large files, a thread budget on a shared machine, a quiet
progress line in a batch job, a trace of what the engine did. Each one is a function in
`pycauset`, and the sections below follow the order of this table.

| setting | default | functions |
|---|---|---|
| memory threshold: objects above it live in files | 1 GiB | [`set_memory_threshold`](../docs/functions/pycauset.set_memory_threshold.md), [`get_memory_threshold`](../docs/functions/pycauset.get_memory_threshold.md) |
| backing directory: where those files go | `.pycauset` in the working directory at import | [`set_backing_dir`](../docs/functions/pycauset.set_backing_dir.md) |
| memory reserve: RAM left free for the machine | 10% of the RAM, at most 2 GiB | [`set_memory_reserve`](../docs/functions/pycauset.set_memory_reserve.md), [`get_memory_reserve`](../docs/functions/pycauset.get_memory_reserve.md) |
| memory pool: freed RAM kept for reuse | 256 MiB | [`set_memory_pool`](../docs/functions/pycauset.set_memory_pool.md), [`get_memory_pool`](../docs/functions/pycauset.get_memory_pool.md) |
| threads (PyCauset's pool and OpenBLAS) | the CPUs this process may use | [`set_num_threads`](../docs/functions/pycauset.set_num_threads.md), [`get_num_threads`](../docs/functions/pycauset.get_num_threads.md) |
| progress line of long calls | on, after 5 seconds | [`set_progress`](../docs/functions/pycauset.set_progress.md) |
| largest export to NumPy | none (only free RAM) | [`set_export_max_bytes`](../docs/functions/pycauset.set_export_max_bytes.md) |
| how bool matrices print | 1 / 0 | [`set_bool_print`](../docs/functions/pycauset.set_bool_print.md), [`get_bool_print`](../docs/functions/pycauset.get_bool_print.md) |
| IO trace of each call | off | [`set_io_trace`](../docs/functions/pycauset.set_io_trace.md), [`last_io_trace`](../docs/functions/pycauset.last_io_trace.md), [`clear_io_traces`](../docs/functions/pycauset.clear_io_traces.md) |
| a log line per heavy call | off | [`pc.debug_mode = True`](../docs/parameters/pycauset.debug_mode.md) |

## Memory threshold and backing directory

A new object up to the memory threshold (1 GiB) lives in RAM. A larger one, or one that does
not fit in free RAM, lives in a file in the backing directory, and works the same, so it can be
larger than RAM. Its `backing_file` attribute names the file, and is `':memory:'` for an object
in RAM.

Set the backing directory once, right after import and before you create anything large, to a
folder on a disk with room. Here the threshold is also lowered to 1 MiB, so that a 2 MB matrix
goes to a file:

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
>>> pc.set_memory_threshold(1024**2)
1048576
>>> M = pc.zeros((500, 500))
>>> M.backing_file == ":memory:"
False
>>> pc.set_memory_threshold(None)
1073741824
```

The file is deleted when the last object using it goes, and every backing directory is cleaned
up at exit (or, after a crash, at the next import). To keep a matrix, save it with
[`pc.save`](../docs/functions/pycauset.save.md)
([[guides/Saving and Loading Data|Saving and Loading Data]]).

```pycon
>>> f = M.backing_file
>>> del M
>>> os.path.exists(f)
False
```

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

[[guides/Storage and Memory|Storage and Memory]] explains how the threshold, the reserve and
the operating system's memory pressure decide where an object lives.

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
| `OPENBLAS_THREAD_TIMEOUT` | how long BLAS threads spin after a call; `import pycauset` sets it to 18 |

[[guides/Performance Guide|Performance Guide]] says why `import pycauset` should come before
`import numpy`.

### Using PyCauset from several Python threads

Long operations (products, `solve`, `inv`, `det`, the eigensolvers, `svd` and the other
factorisations, element-wise operations, `sum`) let other Python threads run while they compute,
so several of them can compute at once. Four determinants
([`pc.det`](../docs/functions/pycauset.det.md)) on four threads:

```pycon
>>> from concurrent.futures import ThreadPoolExecutor
>>> mats = [pc.ones((200, 200)) + pc.identity(200) for _ in range(4)]
>>> with ThreadPoolExecutor(4) as pool:
...     dets = list(pool.map(pc.det, mats))
>>> [round(d) for d in dets]
[201, 201, 201, 201]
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
MemoryError: Export to NumPy (80000 bytes) exceeds the set_export_max_bytes ceiling; pass allow_huge=True via pycauset.to_numpy(...) to override.
>>> pc.set_export_max_bytes(None)
```

[`pc.to_numpy(A, allow_huge=True)`](../docs/functions/pycauset.to_numpy.md) skips the check for
one call ([[guides/Numpy Integration|Numpy Integration]]).

## How bool matrices print

By default a bool matrix prints as 1 and 0.
[`pc.set_bool_print("blocks")`](../docs/functions/pycauset.set_bool_print.md) prints a grid
instead, where the pattern of a large matrix is easier to see. Its cells are `"██"` and `"· "`,
or the text you give as `one` and `zero`:

```pycon
>>> C = pc.causet(6, seed=1).C
>>> print(C)
[[0 0 1 1 1 1]
 [0 0 1 0 1 1]
 [0 0 0 0 1 1]
 [0 0 0 0 0 1]
 [0 0 0 0 0 1]
 [0 0 0 0 0 0]]
>>> previous = pc.set_bool_print("blocks", one="#", zero=".")
>>> print(C)
..####
..#.##
....##
.....#
.....#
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
records each `pc.<op>(...)` call: its operands' shape, dtype and storage, and the kernels the
engine ran.
Tracing covers the functions, not the operators, so write
[`pc.matmul(A, B)`](../docs/functions/pycauset.matmul.md), the same product as `A.dot(B)`, to
trace a product. The storage of an operand is one of:

| storage | meaning |
|---|---|
| `"memory"` | in RAM |
| `"file"` | a saved file |
| `"temp"` | a temporary backing file |
| `"pending"` | a lazy product not computed yet |

[`pc.last_io_trace("matmul")`](../docs/functions/pycauset.last_io_trace.md) returns the most
recent record of that operation, [`pc.last_io_trace()`](../docs/functions/pycauset.last_io_trace.md) the most recent of any. In the session the
threshold is lowered again so that a small matrix is file-backed:

```pycon
>>> pc.set_memory_threshold(1024**2)
1048576
>>> F = pc.zeros((500, 500))
>>> previous = pc.set_io_trace(True)
>>> y = pc.matmul(F, pc.ones(500))
>>> trace = pc.last_io_trace("matmul")
>>> [op["storage"] for op in trace["operands"]]
['temp', 'memory']
>>> trace["kernels"]
['cpu.matvec.gemv']
```

<!--
```python
pc.set_io_trace(previous)
pc.clear_io_traces()
del F, y
pc.set_memory_threshold(None)
```
-->

Traces answer "did this run from the file?" and "which kernel ran?". For a pending product `P`,
[`pc.matmul(P, x)`](../docs/functions/pycauset.matmul.md) shows two `cpu.matvec.gemv` kernels and no matrix product
([[guides/Lazy Evaluation|Lazy Evaluation]]).

## Debug log

With [`pc.debug_mode = True`](../docs/parameters/pycauset.debug_mode.md), each [`pc.matmul`](../docs/functions/pycauset.matmul.md),
`inv`, `solve`, `save` and `load` call writes two lines to the error stream: one naming
each operand's class, shape, dtype and storage (`DenseMatrix 2x2 float64 RAM`), and one with
the time taken (`[pycauset] matmul: 0.000s`).

## Warnings

PyCauset warns, and never fails, when it does something you may not have expected:

| warning | for example |
|---|---|
| `PyCausetDTypeWarning` | `float32` with `float64` computed in `float32` |
| `PyCausetOverflowRiskWarning` | a result that may need a wider integer type than you chose |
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
- [[docs/functions/pycauset.set_memory_threshold.md|pycauset.set_memory_threshold]]
- [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]]
- [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]
- [[docs/functions/pycauset.set_num_threads.md|pycauset.set_num_threads]]
- [[docs/functions/pycauset.last_io_trace.md|pycauset.last_io_trace]]
- [[docs/parameters/pycauset.debug_mode.md|pycauset.debug_mode]]
