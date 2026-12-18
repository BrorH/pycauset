---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.divmod

```python
pycauset.divmod(x, y)
```

Element-wise quotient and remainder: `np.divmod` on PyCauset objects.

`divmod(A, B)` and `np.divmod(A, B)` call this too. The same as
`(pc.floor_divide(x, y), pc.remainder(x, y))`, with their dtypes, values and classes.

## Parameters

* **x** (*matrix, vector, array-like or scalar*): The dividend; its view is applied.
* **y** (*matrix, vector, array-like or scalar*): The divisor (at least one of the two a matrix or vector).

## Returns

* **tuple of matrix or vector**: `x // y` and `x % y`.

## Raises

* **TypeError**: For complex operands, as NumPy's divmod.
