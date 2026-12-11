---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_memory_reserve

```python
pycauset.set_memory_reserve(limit)
```

Set the memory reserve: RAM that PyCauset leaves free for the rest of the machine.

New objects go to files when RAM minus the reserve cannot hold them. The reserve is the
floor of PyCauset's headroom, not all of it: PyCauset also follows the operating system's
own measure of memory pressure (Linux PSI, Windows' low-memory notification), keeps the
data it has not yet written to disk at about two seconds of the disk's writing, gives back
the memory it holds when memory gets short, and pauses its kernels while memory is short
and PyCauset is what grows (Ctrl-C ends a pause). The machine slows to the disk's speed
instead of freezing. Results never depend on it.

## Parameters

* **limit** (*int or None*): The reserve in bytes; 0 uses everything; `None` restores the default (10% of the RAM the process may use, a container's limit included; at most 2 GiB).

## Returns

* **int**: The reserve now in effect.

## Raises

* **TypeError**: `limit` is not an integer or None.
* **ValueError**: `limit` is negative or not below 2**64.

## Examples

```python
import pycauset as pc

pc.set_memory_reserve(4 * 1024**3)   # keep 4 GiB free
assert pc.get_memory_reserve() == 4 * 1024**3
pc.set_memory_reserve(None)
```

## See also

* [[docs/functions/pycauset.get_memory_reserve.md|pycauset.get_memory_reserve]]: the current memory reserve
* [[docs/functions/pycauset.set_memory_threshold.md|pycauset.set_memory_threshold]]: the size from which objects live in files
* [[docs/functions/pycauset.set_memory_pool.md|pycauset.set_memory_pool]]: how much freed storage is kept for reuse
* [[guides/Storage and Memory.md|Storage and Memory]]
