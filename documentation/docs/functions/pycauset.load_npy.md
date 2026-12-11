---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.load_npy

```python
pycauset.load_npy(path)
```

Import a NumPy `.npy` file as a matrix (2-D) or vector (1-D).

The file is memory-mapped while it is read, so it need not fit in RAM twice.

## Parameters

* **path** (*str or Path*): The `.npy` file.

## Returns

* **matrix or vector**: Of the array's dtype (NumPy's dtype names; bool is a bit matrix).

## Raises

* **ValueError**: The array is not 1-D or 2-D.

## Examples

```python
import numpy as np
import pycauset as pc

np.save("a.npy", np.arange(6.0).reshape(2, 3))
assert pc.load_npy("a.npy").shape == (2, 3)
```

## See also

* [[docs/functions/pycauset.load_npz.md|pycauset.load_npz]]: import an array of a .npz archive
* [[docs/functions/pycauset.save_npy.md|pycauset.save_npy]]: export to a .npy file
* [[docs/functions/pycauset.load.md|pycauset.load]]: open a .pycauset file
* [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]: convert between .pycauset, .npy and .npz
* [[guides/Numpy Integration.md|Numpy Integration]]
