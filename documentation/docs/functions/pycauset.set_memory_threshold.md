---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_memory_threshold

```python
pycauset.set_memory_threshold(limit)
```

Set the memory threshold: new objects up to `limit` bytes live in RAM, larger ones in files.

A file-backed object is memory-mapped: the operating system pages it in and out, so it
can be larger than RAM. An object also goes to a file when it does not fit in free RAM.

## Parameters

* **limit** (*int or None*): The threshold in bytes; `None` restores the one in effect at import (1 GiB, or `PYCAUSET_MEMORY_THRESHOLD`).

## Returns

* **int**: The threshold now in effect.

## Raises

* **TypeError**: `limit` is not an integer or None.
* **ValueError**: `limit` is negative or not below 2**64.

## Examples

```python
import pycauset as pc

pc.set_memory_threshold(100 * 1024 * 1024)  # 100 MiB
m = pc.zeros((5000, 5000))                   # 200 MB of float64: a file
pc.set_memory_threshold(None)
```

## See also

* [[docs/functions/pycauset.get_memory_threshold.md|pycauset.get_memory_threshold]]: the current memory threshold
* [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]]: where large objects' files go
* [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]: RAM left free for the rest of the machine
* [[docs/functions/pycauset.set_memory_pool.md|pycauset.set_memory_pool]]: how much freed storage is kept for reuse
* [[guides/Storage and Memory.md|Storage and Memory]]
