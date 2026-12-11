# pycauset.get_num_threads

```python
pycauset.get_num_threads()
```

The number of threads of PyCauset's thread pool: the count `set_num_threads` sets.

## Returns

* **int**: The current count. Until `set_num_threads` is called: `OPENBLAS_NUM_THREADS` or
  `OMP_NUM_THREADS` when set, otherwise the CPUs this process may run on (its affinity mask, not
  the host's count). OpenBLAS's own count can be lower: at most the physical cores (see
  `set_num_threads`).

## Examples

```python
import pycauset as pc

n = pc.get_num_threads()
assert n >= 1
```

## See also

* [[docs/functions/pycauset.set_num_threads.md|pycauset.set_num_threads]]: change it
