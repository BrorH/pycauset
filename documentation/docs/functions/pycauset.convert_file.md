---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.convert_file

```python
pycauset.convert_file(src_path, dst_path, *, dst_format=None, dtype=None, npz_key=None)
```

Convert a file between the `.pycauset`, `.npy` and `.npz` formats.

One pass: the source is mapped (an uncompressed `.npy`, `.npz` member or `.pycauset`
payload) and streamed into the destination, so neither is held whole in memory and nothing
else is written.

## Parameters

* **src_path** (*str or Path*): The source; its suffix (`.pycauset`, `.npy`, `.npz`) gives its format.
* **dst_path** (*str or Path*): The destination.
* **dst_format** (*str or None*): `"pycauset"`, `"npy"` or `"npz"`; `None` takes it from `dst_path`'s suffix.
* **dtype** (*NumPy dtype or None*): The dtype of a NumPy destination's array.
* **npz_key** (*str or None*): The array to read from an `.npz` source (default: the alphabetically first) or its name in an `.npz` destination (default: `"array"`).

## Returns

* **Path**: `dst_path`.

## Raises

* **ValueError**: A format is not one of the three, or cannot be inferred from the suffix, or a `.pycauset` source fails `load`'s checks (its payload does not match its checksum, as `load`).
* **TypeError**: `dtype` with a `.pycauset` destination (a snapshot keeps the source's dtype), or a `.pycauset` source holding a causal set with a NumPy destination (a causal set is not an array: `pc.save_npy(pc.load(src).C, dst)` writes its causal matrix).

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
* [[docs/functions/pycauset.load.md|pycauset.load]]: open a .pycauset file
* [[docs/functions/pycauset.load_npy.md|pycauset.load_npy]]: import a .npy file
* [[docs/functions/pycauset.save_npy.md|pycauset.save_npy]]: export to a .npy file
* [[guides/Saving and Loading Data.md|Saving and Loading Data]]
