---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_memory_pool

```python
pycauset.set_memory_pool(limit)
```

Set how many bytes of freed result storage PyCauset keeps for reuse (the memory pool).

A new result's storage costs the operating system a page fault per 4 KB on its first write;
for an 8 MB result that is about as long as the arithmetic. Freed blocks of at least 128 KiB
are kept, by size, and given to the next result of that size, whose pages are then already
set up: repeated work (loops, iterative methods, sweeps) runs at a steady speed, and large
results most of all (n = 2048 float64 `A + B` about 2.5x faster). The pool holds at most
`limit` bytes, dropping the oldest blocks first, and no block larger than half the limit
(one very large matrix's memory goes back to the system when it is freed); 0 turns it off
and frees what it holds. The default is 256 MiB.

## Parameters

* **limit** (*int or None*): Bytes the pool may hold (>= 0); `None` restores the default.

## Returns

* **int**: The previous limit.

## Raises

* **TypeError**: `limit` is not an integer or None.
* **ValueError**: `limit` is negative or not below 2**64.

## Examples

```python
import pycauset as pc

before = pc.set_memory_pool(512 * 1024**2)  # keep up to 512 MiB
assert pc.get_memory_pool()["limit"] == 512 * 1024**2
pc.set_memory_pool(before)
```

## See also

* [[docs/functions/pycauset.get_memory_pool.md|pycauset.get_memory_pool]]: the memory pool's limit and contents
* [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]: RAM left free for the rest of the machine
* [[docs/functions/pycauset.set_memory_threshold.md|pycauset.set_memory_threshold]]: the size from which objects live in files
* [[guides/Storage and Memory.md|Storage and Memory]]
