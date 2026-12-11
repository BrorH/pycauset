---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.get_memory_threshold

```python
pycauset.get_memory_threshold()
```

The memory threshold: objects up to this many bytes live in RAM, larger ones in files.

## Returns

* **int**: The threshold in bytes (1 GiB unless set).

## Examples

```python
import pycauset as pc

assert pc.get_memory_threshold() > 0
```

## See also

* [[docs/functions/pycauset.set_memory_threshold.md|pycauset.set_memory_threshold]]: the size from which objects live in files
* [[docs/functions/pycauset.get_memory_reserve.md|pycauset.get_memory_reserve]]: the current memory reserve
* [[guides/Storage and Memory.md|Storage and Memory]]
