<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.convert_file

```python
pycauset.convert_file(src_path, dst_path, *, dst_format=None, allow_huge=False, dtype=None, npz_key=None)
```

Convert a file between the `.pycauset`, `.npy` and `.npz` formats.

## Parameters

* **src_path** (*str or Path*): The source; its suffix (`.pycauset`, `.npy`, `.npz`) gives its format.
* **dst_path** (*str or Path*): The destination.
* **dst_format** (*str or None*): `"pycauset"`, `"npy"` or `"npz"`; `None` takes it from `dst_path`'s suffix.
* **allow_huge** (*bool*): Skip the export's size guard (NumPy destinations).
* **dtype** (*NumPy dtype or None*): The dtype of a NumPy destination's array.
* **npz_key** (*str or None*): The array to read from an `.npz` source (default: the alphabetically first) or its name in an `.npz` destination (default: `"array"`).

## Returns

* **Path**: `dst_path`.

## Raises

* **ValueError**: A format is not one of the three, or cannot be inferred from the suffix.
* **TypeError**: `dtype` with a `.pycauset` destination (a snapshot keeps the source's dtype).

## Examples

```python
import numpy as np
import pycauset as pc

pc.save(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]), "A.pycauset")
pc.convert_file("A.pycauset", "A.npy")
pc.convert_file("A.npy", "A_roundtrip.pycauset")
np.savez("bundle.npz", vector0=np.arange(4.0))
pc.convert_file("bundle.npz", "vec.pycauset", npz_key="vector0")
```

## See also

* [[docs/functions/pycauset.save.md|pycauset.save]]: write a .pycauset file
* [[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]]: the export
