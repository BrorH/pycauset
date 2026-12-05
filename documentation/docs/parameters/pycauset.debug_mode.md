# pycauset.debug_mode

```python
pycauset.debug_mode = True
```

When `True`, PyCauset prints diagnostic lines to stderr, prefixed with
`[pycauset]`: the functions `pycauset.matmul`, `inv`, `solve`, `save` and `load` with their
operands (shape, dtype, RAM or file) and, on a second line, the wall time; and changes to the
memory threshold, the buffer pool, the memory reserve and the backing directory. Operators (`A @ B`, `A + B`) write no line: they run natively with no Python
layer in between. Off by default.

For a record you can inspect from code, use [[docs/functions/pycauset.last_io_trace.md|pycauset.last_io_trace]].

## Properties

*   **Type**: *bool*
*   **Default**: `False`
