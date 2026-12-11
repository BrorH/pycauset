---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.clear_io_traces

```python
pycauset.clear_io_traces()
```

Forget the recorded IO traces (a diagnostic helper; nothing depends on them).

## Examples

```python
import pycauset as pc

pc.clear_io_traces()
assert pc.last_io_trace() is None
```

## See also

* [[docs/functions/pycauset.set_io_trace.md|pycauset.set_io_trace]]: turn the IO trace on or off
* [[docs/functions/pycauset.last_io_trace.md|pycauset.last_io_trace]]: the record of a traced call
