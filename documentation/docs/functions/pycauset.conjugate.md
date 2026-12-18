---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.conjugate

```python
pycauset.conjugate(x)
```

The complex conjugate of each element: `np.conjugate` (`np.conj`) on PyCauset objects.

A conjugated view (no copy) for a complex input, as `M.conj()`; a real input as it is, but
bool, which gives int8 as NumPy's (it has no bool loop).

## Parameters

* **x** (*matrix, vector or array-like*): The input.

## Returns

* **matrix or vector**: The conjugate.
