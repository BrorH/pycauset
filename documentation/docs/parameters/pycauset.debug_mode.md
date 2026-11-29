# pycauset.debug_mode

```python
pycauset.debug_mode = True
```

When `True`, PyCauset prints one diagnostic line per event to stderr, prefixed with
`[pycauset]`: the functions `pycauset.matmul`, `inv`, `solve`, `save` and `load` with their
operands (shape, dtype, RAM or file) and wall time, and changes to the memory threshold and
backing directory. Operators (`A @ B`, `A + B`) write no line: they run natively with no Python
layer in between. Off by default.

For a record you can inspect from code, use [[docs/functions/pycauset.last_io_trace.md|pycauset.last_io_trace]].

## Properties

*   **Type**: *bool*
*   **Default**: `False`
