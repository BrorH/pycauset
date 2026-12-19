---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.load_npy

```python
pycauset.load_npy(path, *, mmap_mode=None)
```

Import a NumPy `.npy` file as a matrix (2-D) or vector (1-D).

By default the values are copied (read through a memory map of the file, so it need not fit
in RAM twice). With ``mmap_mode="c"`` (NumPy's name: copy-on-write) a file of a numeric dtype is
mapped instead, as `load` maps a `.pycauset` file: nothing is read or copied until it is
used, and writes go to private copies of the pages they touch (the file never changes).
The file must then stay unchanged while the result is in use: overwriting it (`np.save` to
the same path) makes later reads crash the process, as with NumPy's own memory maps. A bool
array (stored as packed bits) is always copied.

## Parameters

* **path** (*str or Path*): The `.npy` file.
* **mmap_mode** (*None or "c"*): None copies the values; "c" maps the file copy-on-write (above).

## Returns

* **matrix or vector**: Of the array's dtype (NumPy's dtype names; bool is a bit matrix).

## Raises

* **ValueError**: The array is not 1-D or 2-D, or `mmap_mode` is neither None nor "c".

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
