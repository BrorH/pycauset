---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.last_io_trace

```python
pycauset.last_io_trace(op=None)
```

The record of the most recent traced call, or of the most recent call of one operation.

Records are kept only while the trace is on (`set_io_trace(True)`; off by default). Traced
calls are the `pycauset.<op>(...)` functions (`matmul`, `inv`, `solve`, the
decompositions and norms, `trace`, `determinant`, the bitwise functions, ...); operators such
as `a @ b` are not traced, and neither are reductions (`sum`, `max`, ...), element-wise
functions, `kron`, `expm`, `save` and `load`. A traced call that calls another one records
only the outer call.

## Parameters

* **op** (*str or None*): An operation name (`"matmul"`); `None` for the most recent call of any operation.

## Returns

* **dict or None**: A copy of the record, or `None` when there is none.

## Notes

A record holds facts only:

| Key | Meaning |
|---|---|
| `op` | the operation name |
| `operands` | one dict per input: `shape`, `dtype`, `storage`, `backing_file` |
| `kernels` | every kernel the engine ran for the call, in order (`"cpu.matmul.f64"`, ...) |
| `plan` | the call's memory plan (`route`, `claim` bytes, `result_bytes`, `passes`), or `None` |
| `timestamp` | `time.time()` at the start of the call |

`storage` is `"memory"`, `"file"`, `"temp"` (an automatically named file) or `"pending"` (a
lazy product not computed yet).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
before = pc.set_io_trace(True)
pc.matmul(A, A)
t = pc.last_io_trace("matmul")
assert t["op"] == "matmul" and t["operands"][0]["storage"] == "memory"
pc.set_io_trace(before)
```

## See also

* [[docs/functions/pycauset.set_io_trace.md|pycauset.set_io_trace]]: turn the IO trace on or off
* [[docs/functions/pycauset.clear_io_traces.md|pycauset.clear_io_traces]]: forget the recorded traces
* [[guides/Performance Guide.md|Performance Guide]]
