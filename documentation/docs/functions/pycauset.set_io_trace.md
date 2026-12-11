---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_io_trace

```python
pycauset.set_io_trace(enabled)
```

Turn the IO trace (`last_io_trace`) on or off; it is off by default.

When on, each traced call records its operands and the kernels the engine ran, which costs
about 2 microseconds per call: about half of a small call (a 4 x 4 `trace` or `matmul`), nothing
measurable on large ones. Off (the default) the calls run without it. The environment variable
`PYCAUSET_IO_TRACE=1` turns it on at import.

## Parameters

* **enabled** (*bool*): True to record traces, False to stop.

## Returns

* **bool**: Whether it was on before the call.

## Examples

```python
import pycauset as pc

before = pc.set_io_trace(True)
pc.trace(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]))
assert pc.last_io_trace("trace")["op"] == "trace"
pc.set_io_trace(before)
```

## See also

* [[docs/functions/pycauset.last_io_trace.md|pycauset.last_io_trace]]: the record of a traced call
* [[docs/functions/pycauset.clear_io_traces.md|pycauset.clear_io_traces]]: forget the recorded traces
* [[guides/Performance Guide.md|Performance Guide]]
