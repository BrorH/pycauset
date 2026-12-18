---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.full

```python
pycauset.full(shape, fill_value, dtype=None, *, storage=None, max_in_ram_bytes=None)
```

NumPy's `full`: a new vector (`shape` an int) or dense matrix (`shape` a pair), every element
`fill_value`.

## Parameters

* **shape** (*int or tuple*): `n` for a vector, `(rows, cols)` for a matrix.
* **fill_value** (*scalar*): The value (a Python or NumPy scalar).
* **dtype** (*str, type or None*): The element type; by default NumPy's for the value (a Python int is int64, a float float64, a complex complex128, a bool bool).
* **storage** (*str or None*): `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
* **max_in_ram_bytes** (*int or None*): An object larger than this goes to a file.

## Returns

* **DenseVector or DenseMatrix**: Of the dtype.

## Raises

* **TypeError**: A `fill_value` that is not a scalar, a bad shape, or an unknown dtype.

## Examples

```python
import pycauset as pc

print(pc.full((2, 2), 7))
# [ [7 7]
#   [7 7] ]
print(pc.full(3, 0.5, dtype="float32"))  # [0.5 0.5 0.5]
```

## See also

* [[docs/functions/pycauset.zeros.md|pycauset.zeros]]: a new matrix or vector of zeros
* [[docs/functions/pycauset.ones.md|pycauset.ones]]: a new matrix or vector of ones
