# Advanced Usage and Tuning

PyCauset runs well with no settings at all: it picks RAM or a file for each matrix, uses every
core, and keeps part of the RAM free for the rest of the machine. This page lists the knobs for
when you need to steer it: a scratch disk for large files, a thread budget on a shared machine, a
quiet progress line in a batch job, a trace of what the engine did. Each one is a function in
`pycauset`, takes effect at once, and can be read back.

| setting | default | function |
|---|---|---|
| memory threshold: objects above it live in files | 1 GiB | `set_memory_threshold`, `get_memory_threshold` |
| backing directory: where those files go | `.pycauset` in the working directory at import | `set_backing_dir` |
| memory reserve: RAM left free for the machine | 10% of the RAM, at most 2 GiB | `set_memory_reserve`, `get_memory_reserve` |
| memory pool: freed RAM kept for reuse | 256 MiB | `set_memory_pool`, `get_memory_pool` |
| threads (PyCauset's pool and OpenBLAS) | the CPUs this process may use | `set_num_threads`, `get_num_threads` |
| progress line of long calls | on | `set_progress` |
| largest export to NumPy | none (only free RAM) | `set_export_max_bytes` |
| how bool matrices print | 1 / 0 | `set_bool_print`, `get_bool_print` |
| IO trace | off | `set_io_trace`, `last_io_trace`, `clear_io_traces` |
| one log line per heavy call | off | `pc.debug_mode = True` |

## Memory threshold and backing directory

A new object up to the memory threshold lives in RAM. A larger one, or one that does not fit in
free RAM, lives in a memory-mapped file in the backing directory: the operating system pages it
in and out, so it can be larger than RAM, and every operation works on it in place.

Set the backing directory once, right after import, before you create anything large: point it
at a disk with room. Objects made earlier keep their files where they are (a
`PyCausetStorageWarning` says so).

```python
import os
import tempfile

import numpy as np
import pycauset as pc

scratch = tempfile.TemporaryDirectory()        # for the example; a real run names a disk
root = pc.set_backing_dir(scratch.name)        # returns the resolved directory
pc.set_memory_threshold(1024**2)               # 1 MiB: anything larger goes to a file

M = pc.zeros((500, 500))                       # 2 MB of float64: file-backed
print(M.backing_file is not None)              # True
print(os.path.basename(str(M.backing_file)))   # e.g. dense_float_22832_0.pycauset-tmp

small = pc.zeros((10, 10))
print(small.backing_file)                      # :memory:

pc.set_memory_threshold(None)                  # back to the default
print(pc.get_memory_threshold())               # 1073741824
```

A file-backed object's `.pycauset-tmp` file is deleted when the last object using it goes (views
and lazy results share it), and every backing directory used is swept at exit; leftovers of a
crashed run are swept at the next import. To keep a matrix, save it with `pc.save`
([[guides/Saving and Loading Data|Saving and Loading Data]]).

```python
f = str(M.backing_file)
del M
print(os.path.exists(f))                       # False: the temporary file went with M
```

## Memory reserve and memory pool

The **reserve** is RAM PyCauset leaves free for everything else on the machine. New objects go to
files when RAM minus the reserve cannot hold them, and long kernels pause while memory is short
and PyCauset is what grows: the machine slows to the disk's speed instead of freezing. Results
never depend on it.

The **pool** keeps freed blocks of 128 KiB or more and hands them to the next result of the same
size, whose pages are then already set up (the first write to a fresh page costs a page fault).
Loops and iterative methods run at a steady speed; a 2048 x 2048 `A + B` ran about 2.5x faster
from the pool.

```python
pc.set_memory_reserve(4 * 1024**3)             # keep 4 GiB free
print(pc.get_memory_reserve())                 # 4294967296
pc.set_memory_reserve(None)                    # the default

before = pc.set_memory_pool(512 * 1024**2)     # returns the previous limit
print(pc.get_memory_pool()["limit"])           # 536870912
pc.set_memory_pool(before)
```

[[guides/Storage and Memory|Storage and Memory]] explains how the threshold, the reserve and
the operating system's memory pressure decide where an object lives.

## Threads

```python
before = pc.get_num_threads()
pc.set_num_threads(4)          # PyCauset's pool and OpenBLAS: at most 4 threads
print(pc.get_num_threads())    # 4
pc.set_num_threads(before)
```

The default comes from `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS` when set; otherwise PyCauset's
own kernels use the CPUs this process may run on (its affinity mask, so a container's or
`taskset`'s limit counts) and OpenBLAS the physical cores among them. The one setting caps both.
More threads than the machine's hardware threads warns: it adds nothing.
[[guides/Performance Guide|Performance Guide]], "Threads", explains the split and why
`import pycauset` should come before `import numpy`.

### Using PyCauset from several Python threads

Matrix products, matrix-vector products, the LAPACK operations (`solve`, `inv`, `det`, `eig*`,
`svd`, `qr`, `lu`, `cholesky`, `lstsq`, `pinv`), element-wise operations and `sum` on operands
of 16,384 elements or more release the GIL while they compute, so other Python threads run
meanwhile and several of them can compute at once.

```python
from concurrent.futures import ThreadPoolExecutor

rng = np.random.default_rng(0)
mats = [pc.asarray(rng.standard_normal((50, 50))) for _ in range(4)]
with ThreadPoolExecutor(4) as pool:
    dets = list(pool.map(pc.det, mats))
print(len(dets))               # 4
```

Different objects can be used from different threads, and one object can be read by several
threads at once. Do not write to or close an object while another thread computes with it. Closing
one mid-export or mid-save is memory-safe (the operation keeps the storage alive and finishes on
the old values), but the result is undefined, as for a NumPy array resized under a running
computation.

## Long calls: progress and Ctrl-C

Any operation that runs longer than 5 seconds draws one progress line on stderr (the operation,
its stage, a bar, the time spent and left) and erases it when done. Ctrl-C stops a long call
with a `KeyboardInterrupt` whether the line is shown or not. Turn the line off in batch jobs
whose logs should stay clean:

```python
previous = pc.set_progress(False)   # returns the previous setting
pc.set_progress(previous)
```

[[guides/Storage and Memory|Storage and Memory]], "Long calls", shows the line and what Ctrl-C
can interrupt.

## Exports to NumPy

`np.asarray(A)` copies the matrix into RAM. Without a ceiling an export raises `MemoryError` only
when the array would not fit in free RAM. A ceiling stops an accidental export of a 50 GB
file-backed matrix before it starts:

```python
pc.set_export_max_bytes(1000)
try:
    np.asarray(pc.zeros((100, 100)))           # 80,000 bytes
except MemoryError as e:
    print(type(e).__name__)                    # MemoryError
pc.set_export_max_bytes(None)                  # no ceiling
```

`pc.to_numpy(A, allow_huge=True)` skips the check for one call
([[guides/Numpy Integration|Numpy Integration]]).

## How bool matrices print

`"blocks"` prints a bool matrix as a grid, which shows the shape of a causal order at a glance:

```python
previous = pc.set_bool_print("blocks", one="#", zero=".")
print(pc.causet(6, seed=1).C)
# ..####
# ..#.##
# ....##
# .....#
# .....#
# ......
pc.set_bool_print(**previous)                  # back to 1 / 0
```

The default block cells are `"██"` and `"· "`, which need a terminal that shows Unicode.

## IO traces

Tracing is off by default. `pc.set_io_trace(True)` records each traced `pc.<op>(...)` call (the
functions, not the operators: write `pc.matmul(A, B)` rather than `A @ B` to trace a product):
its operands' shape, dtype and storage, and the kernels the engine ran. Storage is `"memory"`,
`"file"` (a saved file), `"temp"` (a temporary backing file) or `"pending"` (a lazy product not
computed yet).

```python
pc.set_memory_threshold(1024**2)
F = pc.zeros((500, 500))                       # file-backed
pc.set_io_trace(True)
y = pc.matmul(F, pc.ones(500))
trace = pc.last_io_trace("matmul")             # the most recent matmul; last_io_trace() any op
print([op["storage"] for op in trace["operands"]])   # ['temp', 'memory']
print(trace["kernels"])                              # ['cpu.matvec.gemv']
pc.set_io_trace(False)
pc.clear_io_traces()                           # forget the records
del F, y
pc.set_memory_threshold(None)
```

Traces answer "did this run from the file?" and "which kernel ran?": a pending product's
`pc.matmul(P, x)` shows two `cpu.matvec.gemv` kernels and no matrix product
([[guides/Lazy Evaluation|Lazy Evaluation]]).

## Debug log

`pc.debug_mode = True` prints one line to stderr for each `pc.matmul`, `inv`, `solve`, `save`
and `load` call (operands, their storage, the time taken) and for each change of the memory
threshold or backing directory:

```python
pc.debug_mode = True
A = pc.asarray(np.eye(3))
B = pc.matmul(A, A)
# [pycauset] matmul DenseMatrix 3x3 float64 RAM @ DenseMatrix 3x3 float64 RAM
# [pycauset] matmul: 0.000s
pc.debug_mode = False
scratch.cleanup()
```

## Warnings

PyCauset's warnings are subclasses of `pc.PyCausetWarning` (dtype, overflow risk, performance,
storage), so they can be filtered or turned into errors as one group or by kind:
[[docs/classes/core/pycauset.PyCausetWarning.md|PyCausetWarning]].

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
