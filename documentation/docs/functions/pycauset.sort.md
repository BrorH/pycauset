---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.sort

```python
pycauset.sort(a, axis=-1, kind=None, order=None, *, stable=None)
```

A sorted copy of each line of `a` (NumPy's `sort`), in NumPy's order.

Each row (`axis=-1` / `1`) or column (`axis=0`) is sorted on its own; `axis=None` sorts every
element into one vector. nan sorts after every number; complex values sort by real part, then
imaginary part, nan parts last (NumPy's order). The result is dense, of `a`'s dtype; every
structure and view is read as its values.

## Parameters

* **a** (*matrix, vector or array-like*): The operand.
* **axis** (*int or None*): `-1` / `1` each row, `0` each column (a vector's only axis is 0), `None` every element.
* **kind** (*str, optional*): NumPy's algorithm names, accepted; every kind gives the same sorted values.
* **order** (*None*): Structured arrays have no counterpart here; anything but None raises ValueError.
* **stable** (*bool, optional*): Accepted as NumPy's; the values are the same either way.

## Returns

* **matrix or vector**: The sorted lines, `a`'s shape (`axis=None`: a vector of every element).

## Raises

* **ValueError**: `order` given, an unknown `kind`, or both `kind` and `stable`.
* **AxisError**: `axis` outside `a`'s dimensions.
