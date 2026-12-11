---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_export_max_bytes

```python
pycauset.set_export_max_bytes(limit)
```

Set the largest NumPy export, in bytes.

`np.asarray(x)`, `np.array(x)` and `pycauset.to_numpy(x)` raise `MemoryError` for an export
above this ceiling (RAM- and file-backed objects alike). Without a ceiling (the default) an
export raises only when the new array would not fit in free RAM. `to_numpy(x, allow_huge=True)`
skips the check.

## Parameters

* **limit** (*int or None*): The ceiling in bytes; `None` removes it.

## Raises

* **TypeError**: `limit` is not an integer or None.
* **ValueError**: `limit` is negative or not below 2**64.

## Examples

```python
import pycauset as pc

pc.set_export_max_bytes(512 * 1024 * 1024)  # exports up to 512 MiB
pc.set_export_max_bytes(None)               # back to the default
```

## See also

* [[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]]: a NumPy array with the same values
* [[docs/functions/pycauset.save_npy.md|pycauset.save_npy]]: export to a .npy file
* [[docs/functions/pycauset.save_npz.md|pycauset.save_npz]]: export to a .npz archive
* [[guides/Numpy Integration.md|Numpy Integration]]
