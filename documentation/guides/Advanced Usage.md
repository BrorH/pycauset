# Advanced Usage & Tuning

These are the knobs you reach for when you need to control memory, threads or storage
location. Most runs do not need any of them.

> **Warning**: These controls are for power users. Changing them can make things
> slower or less stable if you do not know why you are changing them.

## 1. Memory threshold (RAM vs disk)

PyCauset keeps small objects in RAM and moves large ones to disk-backed storage. The
cutoff is the native memory threshold, 1 GB by default.

```python
import pycauset as pc

pc.set_memory_threshold(100 * 1024 * 1024)   # file-backed above 100 MB
print(pc.get_memory_threshold())             # read it back
pc.set_memory_threshold(None)                # reset to the default
```

## 2. Backing directory

Disk-backed payloads live in a `.pycauset` directory under the working directory by
default. Point it somewhere else once, right after import, before you allocate
anything large.

```python
from pathlib import Path
import pycauset as pc

pc.set_backing_dir(Path.cwd() / "pycauset_storage")
```

Changing it later is allowed: objects already made keep their files in the old directory
(you get a `PyCausetStorageWarning` if there are any), and every directory used is swept at
exit.

## 3. Thread count

```python
pc.set_num_threads(4)        # cap parallel work at 4 threads
print(pc.get_num_threads())
```

The default comes from `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS` when set, otherwise the
number of CPUs this process may run on (its affinity mask, so a container's or `taskset`'s limit
counts). The one setting caps PyCauset's own threads and the BLAS / LAPACK calls alike.

### Using PyCauset from several Python threads

Matrix products, matrix-vector products and the LAPACK operations (`solve`, `inv`, `det`,
`eig*`, `svd`, `qr`, `lu`, `cholesky`, `lstsq`, `pinv`) release the GIL while they compute, as do
element-wise operations (`+ - * /`, with matrices or scalars) and `sum` on operands of 16,384
elements or more (smaller ones are faster with the GIL held), so other Python threads run meanwhile and several of them can compute at once. Different objects can
be used from different threads. One object can be read by several threads at once. Do not close or write an object while another thread computes with it. Closing it
mid-export or mid-save is memory-safe, because the operation keeps the storage alive and finishes
on the old values; but the result is undefined, as for a NumPy array resized under a running
computation.

## 4. IO traces

Tracing is off by default; `pc.set_io_trace(True)` turns it on. Each traced `pc.<op>(...)` call
then records its operands (shape, dtype, storage) and the kernels the engine ran. An operand's
storage is `"memory"`, `"file"`, `"temp"` (a temporary backing file) or `"pending"` (a product
not computed yet).

```python
pc.last_io_trace()          # most recent trace, or None
pc.last_io_trace("matmul")  # most recent matmul trace
pc.clear_io_traces()        # reset the log
```

## 5. Temporary files

A file-backed object's `.pycauset-tmp` file is deleted when the last object using it goes (views
share it). To keep a matrix, save it with `pc.save`.

## 6. Other settings

- `pc.set_progress(False)`: no progress line for long calls (on by default; Ctrl-C stops a long
  call either way). [[docs/functions/pycauset.set_progress.md|set_progress]]
- `pc.set_memory_reserve(bytes)`: the RAM PyCauset leaves free for the rest of the machine.
  [[docs/functions/pycauset.set_memory_reserve.md|set_memory_reserve]]
- `pc.set_memory_pool(bytes)`: how much freed RAM storage is kept for reuse (256 MiB by
  default). [[docs/functions/pycauset.set_memory_pool.md|set_memory_pool]]
- `pc.set_export_max_bytes(bytes)`: a ceiling on exports to NumPy.
  [[docs/functions/pycauset.set_export_max_bytes.md|set_export_max_bytes]]
- `pc.set_bool_print("blocks")`: bool matrices print as a grid of blocks instead of 1 / 0.
  [[docs/functions/pycauset.set_bool_print.md|set_bool_print]]

[[guides/Storage and Memory|Storage and Memory]] explains the memory settings.
See [[docs/index|API Reference]] for exact signatures.
