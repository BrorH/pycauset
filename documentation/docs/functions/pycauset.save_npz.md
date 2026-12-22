---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.save_npz

```python
pycauset.save_npz(obj, path, *, dtype=None, key='array')
```

Write a matrix or vector to a NumPy `.npz` archive (stored, uncompressed, as `np.savez`).

The values are streamed into the archive as `save_npy` writes them: read once, never held
whole in NumPy. `load_npz` maps the array back.

## Parameters

* **obj** (*matrix or vector*): The object.
* **path** (*str or Path*): The archive: exactly this path (`numpy.savez` appends `.npz`).
* **dtype** (*NumPy dtype or None*): The array's dtype in the archive.
* **key** (*str*): The array's name in the archive.

## Returns

* **Path**: `path`.

## Examples

```python
import numpy as np
import pycauset as pc

pc.save_npz(pc.vector([1.0, 2.0]), "v.npz", key="v")
assert np.load("v.npz")["v"].tolist() == [1.0, 2.0]
```

## See also

* [[docs/functions/pycauset.save_npy.md|pycauset.save_npy]]: export to a .npy file
* [[docs/functions/pycauset.load_npz.md|pycauset.load_npz]]: import an array of a .npz archive
* [[guides/Numpy Integration.md|Numpy Integration]]
