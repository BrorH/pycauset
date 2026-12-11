---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_num_threads

```python
pycauset.set_num_threads(n)
```

Set the number of threads of PyCauset's thread pool and of OpenBLAS (one budget).

One thread budget for the whole engine: `set_num_threads(n)` caps PyCauset's thread pool
(element-wise, reductions, structured kernels) **and** OpenBLAS (matrix products and every
LAPACK kernel: solve, inverse, eigen, SVD), OpenBLAS at most at the physical cores.

## Parameters

* **n** (*int*): The number of threads, at least 1. More than the machine's CPUs adds no parallelism (the pool has one worker per hardware thread) and makes every loop shorter than `n` run on one thread: that warns.

## Raises

* **TypeError**: `n` is not an integer.
* **ValueError**: `n` is below 1 or above 2**31 - 1 (OpenBLAS's count is a C int).

## Notes

The default:

* `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS` when set (then also the BLAS budget, as in an
  MPI / Slurm job with one thread per rank);
* otherwise the CPUs this process may run on (the affinity mask, `taskset`, not the host's
  count) for PyCauset's own kernels, and the **physical cores** among them for OpenBLAS
  (matrix products and LAPACK kernels; hyperthread siblings counted once, as Intel MKL does).
  OpenBLAS gains nothing from a core's second hardware thread and its factorizations slow
  down on them: on a 10-core / 20-thread CPU, `solve` / `det` at n = 1024 ran 3x slower on
  20 threads than on 6, while PyCauset's own path-count product `C @ C` was fastest on all
  20. On a CPU without hyperthreading both counts are the same. The OpenBLAS count is set
  once and changes only through `set_num_threads`.

`set_num_threads(n)` (or one of the variables) sets PyCauset's count to `n` and OpenBLAS's to
`n` or the physical cores, whichever is fewer: past them OpenBLAS's workers oversubscribe the
CPUs (qr at n = 1500 on a 4-core machine: 0.27 s on 4 threads, 3.2 s on 8; on a 10-core /
20-thread CPU, 5.6 s on 19 or 20 threads against 0.19 s on 16).

A forked child (`multiprocessing` with the fork start method) builds its own pool.

## Examples

```python
import os
import pycauset as pc

before = pc.get_num_threads()
pc.set_num_threads(max(1, (os.cpu_count() or 2) // 2))  # half the cores
pc.set_num_threads(before)
```

## See also

* [[docs/functions/pycauset.get_num_threads.md|pycauset.get_num_threads]]: the current thread count
* [[docs/functions/pycauset.set_progress.md|pycauset.set_progress]]: the progress bar of long calls
* [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]: RAM left free for the rest of the machine
* [[guides/Performance Guide.md|Performance Guide]]
