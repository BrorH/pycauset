---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.load_npy

```python
pycauset.load_npy(path, *, mmap_mode='c')
```

Import a NumPy `.npy` file as a matrix (2-D) or vector (1-D).

By default (``mmap_mode="c"``, NumPy's name: copy-on-write) a file of a numeric dtype is
mapped, as `load` maps a `.pycauset` file: nothing is read or copied until it is used, and
writes go to private copies of the pages they touch (the file never changes). The file must
then stay unchanged while the result is in use: overwriting it in place (`np.save` to the
same path truncates and rewrites it) makes later reads crash the process, as with NumPy's own
memory maps; `pc.save_npy` replaces the file instead and is safe. With ``mmap_mode=None`` the
values are copied into a new storage, read once. A bool array (stored as packed bits) or a
byte-swapped one is always copied, a panel at a time (never the whole array in NumPy).

## Parameters

* **path** (*str or Path*): The `.npy` file.
* **mmap_mode** (*"c" or None*): "c" (the default) maps the file copy-on-write; None copies the values.

## Returns

* **matrix or vector**: Of the array's dtype (NumPy's dtype names; bool is a bit matrix).

## Raises

* **ValueError**: The array is not 1-D or 2-D, or `mmap_mode` is neither "c" nor None.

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
