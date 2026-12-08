---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.load_npz

```python
pycauset.load_npz(path, *, key=None)
```

Import one array of a NumPy `.npz` archive as a matrix (2-D) or vector (1-D).

## Parameters

* **path** (*str or Path*): The `.npz` archive.
* **key** (*str or None*): The array's name; `None` takes the alphabetically first.

## Returns

* **matrix or vector**: Of the array's dtype.

## Raises

* **ValueError**: The archive is empty, or the array is not 1-D or 2-D.
* **KeyError**: No array is named `key`.

## Examples

```python
import numpy as np
import pycauset as pc

np.savez("bundle.npz", v=np.arange(4.0))
assert pc.load_npz("bundle.npz", key="v").shape == (4,)
```

## See also

* [[docs/functions/pycauset.save_npz.md|pycauset.save_npz]]: write one
* [[docs/functions/pycauset.load_npy.md|pycauset.load_npy]]: from a .npy file
