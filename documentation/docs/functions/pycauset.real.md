---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.real

```python
pycauset.real(val)
```

The real part of each element: `np.real` on PyCauset objects (`M.real` too).

A complex input gives its real dtype (complex128: float64); a real input is returned as it
is, as NumPy's. A Hermitian matrix gives a symmetric one.

## Parameters

* **val** (*matrix, vector or array-like*): The input; its view is applied.

## Returns

* **matrix or vector**: The real parts.
