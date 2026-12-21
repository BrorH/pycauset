---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.save_npy

```python
pycauset.save_npy(obj, path, *, dtype=None)
```

Write a matrix or vector to a NumPy `.npy` file.

The values are streamed into the file a panel of rows at a time (any class, dtype and view;
a transposed matrix in Fortran order, as stored): the object is read once and never held
whole in NumPy, so a file-backed matrix larger than the memory is written as one (past the
memory a structured class or view in its own dtype is written out by the engine straight into
the file, each value once). The file is
replaced atomically when complete, so an object loaded from it with `load_npy` keeps its
mapping of the old file.

## Parameters

* **obj** (*matrix or vector*): The object.
* **path** (*str or Path*): The file: exactly this path (`numpy.save` appends `.npy` to a path without it).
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
* [[guides/Numpy Integration.md|Numpy Integration]]
