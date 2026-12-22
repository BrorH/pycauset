---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.imag

```python
pycauset.imag(val)
```

The imaginary part of each element: `np.imag` on PyCauset objects (`M.imag` too).

A complex input gives its real dtype; a real input gives zeros of its own dtype, as NumPy's.

## Parameters

* **val** (*matrix, vector or array-like*): The input; its view is applied.

## Returns

* **matrix or vector**: The imaginary parts.
