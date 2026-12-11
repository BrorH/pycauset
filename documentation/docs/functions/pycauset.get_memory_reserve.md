---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.get_memory_reserve

```python
pycauset.get_memory_reserve()
```

The memory reserve: bytes of RAM PyCauset leaves free for the rest of the machine.

## Returns

* **int**: The reserve in bytes (10% of the RAM the process may use, a container's limit included; at most 2 GiB; unless set).

## Examples

```python
import pycauset as pc

assert pc.get_memory_reserve() > 0
```

## See also

* [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]: RAM left free for the rest of the machine
* [[docs/functions/pycauset.get_memory_threshold.md|pycauset.get_memory_threshold]]: the current memory threshold
* [[guides/Storage and Memory.md|Storage and Memory]]
