---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.get_memory_pool

```python
pycauset.get_memory_pool()
```

The memory pool's limit and the bytes of freed storage it holds now.

## Returns

* **dict**: `limit` (bytes, 0 when off) and `held` (bytes).

## Examples

```python
import pycauset as pc

info = pc.get_memory_pool()
assert 0 <= info["held"] <= info["limit"] or info["limit"] == 0
```

## See also

* [[docs/functions/pycauset.set_memory_pool.md|pycauset.set_memory_pool]]: how much freed storage is kept for reuse
* [[docs/functions/pycauset.get_memory_reserve.md|pycauset.get_memory_reserve]]: the current memory reserve
* [[guides/Storage and Memory.md|Storage and Memory]]
