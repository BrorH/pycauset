---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.zeros

```python
pycauset.zeros(shape, *, dtype='float64', storage=None, max_in_ram_bytes=None)
```

A new vector (`shape` an int) or dense matrix (`shape` a pair) filled with zeros.

## Parameters

* **shape** (*int or tuple*): `n` for a vector, `(rows, cols)` for a matrix (integers; a float with a whole value such as `2.0` is taken as one, other values raise).
* **dtype** (*str or type*): The element type, float64 as in NumPy: every PyCauset dtype (`"bool"`, `"int8"` ... `"uint64"`, `"float16"` ... `"float64"`, `"complex_float16"` ... `"complex_float64"`), and Python `int`, `float`, `bool` or NumPy dtypes.
* **storage** (*str or None*): `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
* **max_in_ram_bytes** (*int or None*): An object larger than this goes to a file.

## Returns

* **DenseVector or DenseMatrix**: Of the dtype.

## Raises

* **TypeError**: A shape that is not an int or a tuple of ints, or an unknown dtype.
* **ValueError**: A shape of 3 or more dimensions, or an unknown `storage`.

## Examples

```python
import pycauset as pc

print(pc.zeros((2, 3)))                   # float64 by default
# [ [0. 0. 0.]
#   [0. 0. 0.]]
# a vector
print(pc.zeros(4, dtype="int16"))  # [0 0 0 0]
# bit-packed
print(pc.zeros((2, 2), dtype="bool").dtype)  # bool
```

## See also

* [[docs/functions/pycauset.ones.md|pycauset.ones]]: a new matrix or vector of ones
* [[docs/functions/pycauset.empty.md|pycauset.empty]]: a new matrix or vector, elements not set
* [[docs/functions/pycauset.identity.md|pycauset.identity]]: an identity matrix (no stored elements)
* [[docs/functions/pycauset.matrix.md|pycauset.matrix]]: a matrix from 2-D data, or a block matrix from a grid
* [[docs/functions/pycauset.vector.md|pycauset.vector]]: a vector from 1-D data
