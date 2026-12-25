---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.around

```python
pycauset.around(a, decimals=0, out=None)
```

Element-wise rounding to `decimals` places: `np.round` on PyCauset objects.

`np.round(M, d)`, `np.around(M, d)`, `M.round(d)` and `round(M)` call this too. NumPy's
values: halves to even, computed as NumPy does (x * 10**d, rounded, / 10**d in the dtype,
so 2.675 rounds to 2.67 or 2.68 as NumPy's does); negative `decimals` round to tens,
hundreds, ... A float or complex result keeps the dtype; an integer one too, widened where a
value needs it (`round(127, -1)` of int8 is 130 in int16; NumPy wraps). A triangle, diagonal
or symmetric matrix keeps its class.

## Parameters

* **a** (*matrix, vector or array-like*): The input; its view is applied.
* **decimals** (*int*): The number of decimal places (negative: places left of the point).
* **out** (*matrix or vector, optional*): The output: the result written into it (its class, dtype and shape exactly; no casting).

## Returns

* **matrix or vector**: The rounded values.

## Raises

* **TypeError**: For a bool input with `decimals` other than 0 (NumPy has no loop), or an `out` of another class or dtype than the result.
