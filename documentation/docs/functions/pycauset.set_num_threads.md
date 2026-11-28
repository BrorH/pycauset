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
  count). Matrix products and LAPACK kernels use the same count (as NumPy's OpenBLAS does); it
  is set once and changes only through `set_num_threads`.

A forked child (`multiprocessing` with the fork start method) builds its own pool.

## Example

```python
import pycauset
import os

# Use half the available cores
cores = os.cpu_count()
pycauset.set_num_threads(cores // 2)
```
