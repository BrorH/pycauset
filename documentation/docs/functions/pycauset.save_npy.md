---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.save_npy

```python
pycauset.save_npy(obj, path, *, allow_huge=False, dtype=None)
```

Write a matrix or vector to a NumPy `.npy` file, through the size-guarded export.

## Parameters

* **obj** (*matrix or vector*): The object.
* **path** (*str or Path*): The file: exactly this path (`numpy.save` appends `.npy` to a path without it).
* **allow_huge** (*bool*): Skip the export's size guard.
* **dtype** (*NumPy dtype or None*): The array's dtype in the file. NumPy has no `complex_float16`: such an object is written as complex64 (and `load_npy` reads it back as `complex_float32`).

## Returns

* **Path**: `path`.

## Examples

```python
import numpy as np
import pycauset as pc

pc.save_npy(pc.matrix([ [1, 2], [3, 4] ]), "m.npy")
assert np.load("m.npy").tolist() == [ [1, 2], [3, 4] ]
```

## See also

* [[docs/functions/pycauset.save_npz.md|pycauset.save_npz]]: export to a .npz archive
* [[docs/functions/pycauset.load_npy.md|pycauset.load_npy]]: import a .npy file
* [[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]]: a NumPy array with the same values
* [[docs/functions/pycauset.set_export_max_bytes.md|pycauset.set_export_max_bytes]]: the size guard of NumPy exports
* [[guides/Numpy Integration.md|Numpy Integration]]
