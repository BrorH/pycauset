# pycauset.set_num_threads

Sets the number of threads to use for parallel operations.

## Syntax

```python
pycauset.set_num_threads(n)
```

## Parameters

| Parameter | Type | Description |
| :--- | :--- | :--- |
| `n` | `int` | The number of threads to use. Must be $\ge 1$. |

## Description

One thread budget for the whole engine: `set_num_threads(n)` caps PyCauset's thread pool
(element-wise, reductions, structured kernels) **and** OpenBLAS (matrix products and every
LAPACK kernel: solve, inverse, eigen, SVD).

The default:

* `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS` when set (then also the BLAS budget, as in an
  MPI / Slurm job with one thread per rank);
* otherwise the CPUs this process may run on (the affinity mask, `taskset`, not the host's
  count) for PyCauset's own kernels, and the **physical cores** among them for OpenBLAS
  (matrix products and LAPACK kernels; hyperthread siblings counted once, as Intel MKL does).
  OpenBLAS gains nothing from a core's second hardware thread and its factorizations slow down
  on them: on a 10-core / 20-thread CPU, `solve` / `det` at n = 1024 ran 3x slower on 20
  threads than on 6, while PyCauset's own path-count product `C @ C` was fastest on all 20.
  On a CPU without hyperthreading both counts are the same. The OpenBLAS count is set once and
  changes only through `set_num_threads`.

`set_num_threads(n)` (or one of the variables) sets both to `n`: an explicit count is used as
given.

A forked child (`multiprocessing` with the fork start method) builds its own pool.

## Example

```python
import pycauset
import os

# Use half the available cores
cores = os.cpu_count()
pycauset.set_num_threads(cores // 2)
```
