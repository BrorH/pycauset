---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_backing_dir

```python
pycauset.set_backing_dir(path)
```

Set the directory of the files behind large matrices and vectors.

Objects above the memory threshold live in automatically named files in this directory
(default: `PYCAUSET_BACKING_DIR` when set, otherwise `.pycauset` in the working directory at
import). They are deleted with their
objects, and leftovers of crashed runs are swept at import.

## Parameters

* **path** (*str or Path*): The directory; created now if it does not exist.

## Returns

* **Path**: The resolved directory.

## Raises

* **FileExistsError**: `path` is an existing file.

## Notes

Call it once, right after importing PyCauset and before creating large matrices: objects
created earlier stay in the old directory (a `PyCausetStorageWarning` says so when this
process has files there).

## Examples

```python
import pycauset as pc

pc.set_backing_dir("pycauset_tmp")  # e.g. a scratch disk with room
M = pc.zeros((5000, 5000), dtype=pc.int32)
```

## See also

* [[docs/functions/pycauset.set_memory_threshold.md|pycauset.set_memory_threshold]]: the size from which objects live in files
* [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]: RAM left free for the rest of the machine
* [[docs/functions/pycauset.save.md|pycauset.save]]: write a .pycauset file
* [[guides/Storage and Memory.md|Storage and Memory]]
