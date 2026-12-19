---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.vector

```python
pycauset.vector(source, dtype=None, *, storage=None, max_in_ram_bytes=None)
```

A vector from 1-D data (NumPy's 1-D `np.array`).

## Parameters

* **source** (*sequence or numpy.ndarray*): 1-D data: a list, a tuple, a NumPy array, or a PyCauset vector (returned as it is).
* **dtype** (*str, type or None*): The element type (`"float64"`, `"int32"`, `float`, `int`, a NumPy dtype). Without it a NumPy array keeps its dtype and Python ints are int32 (NumPy: int64).
* **storage** (*str or None*): `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
* **max_in_ram_bytes** (*int or None*): An object larger than this goes to a file.

## Returns

* **DenseVector**: Of the dtype.

## Raises

* **TypeError**: 2-D or scalar input, an unknown dtype, or `dtype` / placement with a vector as input.
* **ValueError**: A `storage` other than "ram" / "disk".
* **OverflowError**: A Python int beyond 64 bits (NumPy's message).

## Examples

```python
import pycauset as pc

v = pc.vector([1, 2, 3])                     # int32
w = pc.vector([1 + 2j, 3 - 4j], dtype="complex_float32")
assert v.dtype == "int32" and w.shape == (2,)
```

## See also

* [[docs/functions/pycauset.matrix.md|pycauset.matrix]]: a matrix from 2-D data, or a block matrix from a grid
* [[docs/functions/pycauset.array.md|pycauset.array]]: a vector or matrix, by the data's dimension
* [[docs/functions/pycauset.zeros.md|pycauset.zeros]]: a new matrix or vector of zeros
* [[docs/functions/pycauset.ones.md|pycauset.ones]]: a new matrix or vector of ones
* [[guides/Vector Guide.md|Vector Guide]]
