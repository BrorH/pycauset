---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.argsort

```python
pycauset.argsort(a, axis=-1, kind=None, order=None, *, stable=None)
```

The positions that sort each line of `a` (NumPy's `argsort`), int64.

Each row (`axis=-1` / `1`) or column (`axis=0`) on its own; `axis=None` every element in
flattened (row-major) order. NumPy's order (nan last, complex by real then imaginary part).
Always stable: equal values keep their order, NumPy's `kind="stable"`, whatever `kind` says
(NumPy's default quicksort may order ties differently).

## Parameters

* **a** (*matrix, vector or array-like*): The operand.
* **axis** (*int or None*): `-1` / `1` each row, `0` each column (a vector's only axis is 0), `None` every element.
* **kind** (*str, optional*): NumPy's algorithm names, accepted; the result is the stable order.
* **order** (*None*): Structured arrays have no counterpart here; anything but None raises ValueError.
* **stable** (*bool, optional*): Accepted as NumPy's; the result is the stable order.

## Returns

* **matrix or vector**: int64 positions along the axis, `a`'s shape (`axis=None`: a vector).

## Raises

* **ValueError**: `order` given, an unknown `kind`, or both `kind` and `stable`.
* **AxisError**: `axis` outside `a`'s dimensions.
