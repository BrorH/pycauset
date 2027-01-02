---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.to_numpy

```python
pycauset.to_numpy(obj, *, allow_huge=False, dtype=None, copy=True)
```

A new NumPy array with the values of a matrix, vector or block matrix.

`np.asarray(x)` does the same with the default arguments. The export is always a copy in
memory: an array that would not fit in free RAM, or is above the `set_export_max_bytes`
ceiling, raises. For a matrix larger than the memory, `save` it, turn the file into a `.npy`
with `convert_file`, and open that with `np.load(path, mmap_mode="r")`.

## Parameters

* **obj** (*matrix, vector or BlockMatrix*): The object to export.
* **allow_huge** (*bool*): Skip the ceiling, and the safety margin kept of the free RAM. An array larger than the memory the machine has free still raises.
* **dtype** (*NumPy dtype or None*): The result's dtype (converted after the export; the guard counts both arrays).
* **copy** (*bool*): Must be True: every export is a new array (NumPy raises for `copy=False` when a copy is needed, and so does this).

## Returns

* **numpy.ndarray**: The values.

## Raises

* **MemoryError**: The array does not fit in free RAM, or is above the ceiling.
* **ValueError**: `copy=False`.
* **TypeError**: `obj` is a CausalSet: it is not an array; export its causal matrix, `c.C` (the same for `save_npy`, `save_npz` and `convert_file`).

## Examples

```python
import pycauset as pc
import numpy as np

M = pc.zeros((3, 3), dtype="float32")
arr = pc.to_numpy(M)
assert isinstance(arr, np.ndarray) and arr.dtype == np.float32
wide = pc.to_numpy(M, dtype=np.float64)
```

## See also

* [[docs/functions/pycauset.asarray.md|pycauset.asarray]]: the same, under NumPy's asarray name
* [[docs/functions/pycauset.save_npy.md|pycauset.save_npy]]: export to a .npy file
* [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]: a saved matrix as a .npy file, which NumPy can open without reading it whole
* [[docs/functions/pycauset.set_export_max_bytes.md|pycauset.set_export_max_bytes]]: the size guard of NumPy exports
* [[guides/Numpy Integration.md|Numpy Integration]]
