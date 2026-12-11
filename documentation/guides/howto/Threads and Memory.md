# Control threads and memory

**Task:** decide how many cores PyCauset uses, how much RAM it may take, and where its files go;
and see which kernels a call actually ran.

## Threads

```python
import pycauset as pc

print(pc.get_num_threads())    # 20 on a 10-core / 20-thread PC: every CPU this process may use
before = pc.get_num_threads()
pc.set_num_threads(4)          # PyCauset's pool and OpenBLAS share this budget
print(pc.get_num_threads())    # 4
pc.set_num_threads(before)
```

One setting caps everything: PyCauset's own kernels (element-wise, reductions, the causal-set
kernels) and OpenBLAS (matrix products and every LAPACK routine). OpenBLAS gets at most the
physical cores, because its factorizations slow down on a core's second hardware thread (on a 10-core / 20-thread CPU, `qr` at n = 1500 took 5.6 s on 20 threads against 0.19 s on 16;
Performance Guide). The default
honours `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS` when set, as in an MPI or Slurm job with one
thread per rank, and otherwise the CPUs this process may run on (a container's or `taskset`'s
limit counts).

## Memory

Three numbers decide where new objects live:

```python
print(pc.get_memory_threshold())   # 1073741824: objects above 1 GiB go to files
print(pc.get_memory_reserve())     # 2147483648 here: RAM left free for the rest of the machine
print(pc.get_memory_pool())        # {'limit': 268435456, 'held': 0}: freed blocks kept for reuse

pc.set_memory_threshold(256 * 1024**2)   # files above 256 MiB
pc.set_memory_reserve(4 * 1024**3)       # leave 4 GiB free
pc.set_memory_threshold(None)            # back to the defaults
pc.set_memory_reserve(None)
```

- **Threshold.** A new object above it is placed in a memory-mapped file; below it, in RAM if it
  fits the free RAM minus the reserve, otherwise in a file too. Objects never move after they
  are made.
- **Reserve.** By default 10% of the RAM the process may use, at most 2 GiB. It is a floor:
  PyCauset also follows the operating system's own memory-pressure signal, keeps its unwritten
  file data to about two seconds of the disk's writing, and pauses its kernels while memory is
  short and PyCauset is what grows. The machine slows to the disk's speed instead of freezing.
- **Pool.** Freed result storage of 128 KiB or more is kept (256 MiB by default) and handed to
  the next result of the same size, whose pages are then already mapped: loops and iterative
  methods run at a steady speed. `pc.set_memory_pool(0)` turns it off.

## Where the files go

```python
import tempfile

scratch = tempfile.TemporaryDirectory()
pc.set_backing_dir(scratch.name)   # call once, right after import, before large objects
```

The default is `.pycauset` in the working directory at import. Choose a fast disk with room for
your largest matrices; a file that does not fit raises `MemoryError` at once instead of filling
the disk.

## See what ran

An IO trace records each call's operands (shape, dtype, in memory or in a file) and the kernels
the engine chose:

```python
c = pc.causet(n=3000, seed=1)
pc.set_io_trace(True)
pc.eigvalsh(pc.pauli_jordan(c), k=4)
trace = pc.last_io_trace()
pc.set_io_trace(False)
print(trace["op"], trace["operands"][0]["storage"])   # eigvalsh memory
print(set(trace["kernels"]))       # {'cpu.matvec.bit_closure'}: products over the causal bits
```

Here the top-k solver multiplied over the bits each time and never formed the dense matrix.

## Why

PyCauset is meant to run on the machine you are using, next to your editor and browser, as well
as on a cluster node. The defaults aim at both: every core, files only when RAM is short, and a
margin of RAM left free. Results never depend on these settings; only speed and placement do.

## See also

- [[docs/functions/pycauset.set_num_threads.md|pycauset.set_num_threads]],
  [[docs/functions/pycauset.set_memory_threshold.md|pycauset.set_memory_threshold]],
  [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]],
  [[docs/functions/pycauset.set_memory_pool.md|pycauset.set_memory_pool]]
- [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]],
  [[docs/functions/pycauset.set_io_trace.md|pycauset.set_io_trace]]
- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]
- [[guides/Advanced Usage|Advanced Usage]]
- [[guides/Performance Guide|Performance Guide]]
