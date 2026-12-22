---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_memory_limit

```python
pycauset.set_memory_limit(limit)
```

Cap the memory PyCauset may hold, for sharing a machine with other work.

New objects live in RAM while they fit in the memory budget: the free memory less the
reserve (`set_memory_reserve`), less the working memory of running calls. A limit caps that
budget further: at most `limit` bytes less what PyCauset's process already holds (its private
memory; mapped file pages, which the OS reclaims, are not counted). Past it new objects go to
memory-mapped files and kernels take smaller working buffers. Objects already created stay
where they are. Objects below 1 MiB stay in RAM whatever the limit.

## Parameters

* **limit** (*int or None*): The cap in bytes; `None` restores the one in effect at import (none, or `PYCAUSET_MEMORY_LIMIT`).

## Returns

* **int or None**: The limit now in effect (None: none).

## Raises

* **TypeError**: `limit` is not an integer or None.
* **ValueError**: `limit` is negative or not below 2**64.

## Examples

```python
import pycauset as pc

pc.set_memory_limit(8 * 1024**3)  # hold at most 8 GiB; larger results go to files
m = pc.zeros((5000, 5000))
pc.set_memory_limit(None)
```

## See also

* [[docs/functions/pycauset.get_memory_limit.md|pycauset.get_memory_limit]]: the current memory limit
* [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]: RAM left free for the rest of the machine
* [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]]: where the files go
* [[docs/functions/pycauset.set_memory_pool.md|pycauset.set_memory_pool]]: how much freed storage is kept for reuse
* [[guides/Storage and Memory.md|Storage and Memory]]
