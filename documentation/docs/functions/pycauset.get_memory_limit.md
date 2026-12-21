---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.get_memory_limit

```python
pycauset.get_memory_limit()
```

The memory limit: the most memory PyCauset may hold, or None when there is none.

## Returns

* **int or None**: The limit in bytes; None (the default, unless `PYCAUSET_MEMORY_LIMIT` is set): the free memory less the reserve is the only bound.

## Examples

```python
import pycauset as pc

assert pc.get_memory_limit() is None
```

## See also

* [[docs/functions/pycauset.set_memory_limit.md|pycauset.set_memory_limit]]: a cap on the memory PyCauset may hold
* [[docs/functions/pycauset.get_memory_reserve.md|pycauset.get_memory_reserve]]: the current memory reserve
* [[guides/Storage and Memory.md|Storage and Memory]]
