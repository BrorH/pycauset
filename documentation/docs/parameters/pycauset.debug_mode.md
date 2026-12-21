# pycauset.debug_mode

```python
pycauset.debug_mode = True
```

When `True`, PyCauset prints diagnostic lines to stderr, prefixed with
`[pycauset]`: the functions `pycauset.matmul`, `inv`, `solve`, `save` and `load` with their
operands (shape, dtype, RAM or file) and, on a second line, the wall time; and changes to the
memory limit, the buffer pool, the memory reserve and the backing directory. Operators (`A @ B`, `A + B`) write no line of that kind: they run natively with no Python
layer in between. Off by default.

The engine also reports its own decisions as it makes them, for every call, operators
included: `kernel:` the routine a call chose (for example `cpu.lu_factor`, the LU
factorization, then `cpu.lu_solve`, its triangular solves; a repeat of the same routine is not printed again), and `storage:` an object
placed in a file in the backing directory instead of RAM, with the reason (a placement request
such as `storage="disk"`, or not fitting in the memory budget).

For a record you can inspect from code, use [[docs/functions/pycauset.last_io_trace.md|pycauset.last_io_trace]].

## Properties

*   **Type**: *bool* (anything else raises TypeError)
*   **Default**: `False`

## Example

```python
import pycauset as pc

pc.debug_mode = True
A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
B = pc.inv(A)
# on stderr:
# [pycauset] inv DenseMatrix 2x2 float64 RAM
# [pycauset] kernel: cpu.lu_factor
# [pycauset] kernel: cpu.lu_solve
# [pycauset] inv: 0.000s
pc.debug_mode = False
```

The time is the call's own: a product that returns a lazy result shows the time to build the
recipe, and the work appears later, in the call that reads the values
([[guides/Lazy Evaluation.md|Lazy Evaluation]]).

## See also

* [[docs/functions/pycauset.set_io_trace.md|pycauset.set_io_trace]], [[docs/functions/pycauset.last_io_trace.md|last_io_trace]]: the same information as a record
* [[docs/functions/pycauset.set_progress.md|pycauset.set_progress]]: the progress line of long calls
* [[guides/Performance Guide.md|Performance Guide]]
