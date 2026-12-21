---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.array

```python
pycauset.array(source, dtype=None, *, storage=None, max_in_ram_bytes=None)
```

A vector from 1-D data or a matrix from 2-D data (NumPy's `np.array`).

The general constructor: 1-D data gives a `DenseVector` (as `vector`), 2-D data a
`DenseMatrix` (as `matrix`); bool data is stored as bits. A 2-D grid whose elements are all
matrices gives a `BlockMatrix`. PyCauset has no arrays of other dimensions.

## Parameters

* **source** (*sequence, numpy.ndarray or matrix*): Nested lists / tuples, a NumPy array, a grid of matrices, or a PyCauset matrix or vector (returned as it is).
* **dtype** (*str, type or None*): The element type. Without it a NumPy array keeps its dtype and Python ints are int32 (NumPy: int64; DType System §3.2).
* **storage** (*str or None*): `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
* **max_in_ram_bytes** (*int or None*): An object larger than this goes to a file.

## Returns

* **DenseMatrix, DenseVector or BlockMatrix**: By the input.

## Raises

* **TypeError**: Scalar or 3-D input, a grid mixing matrices and numbers, a grid of NumPy arrays (make each block a PyCauset matrix), an unknown dtype, or `dtype` / placement with a matrix or a block grid as input.
* **ValueError**: Rows of different lengths, or a `storage` other than "ram" / "disk".
* **OverflowError**: A Python int beyond 64 bits (NumPy's message).

## Examples

```python
import pycauset as pc

v = pc.array([1.0, 2.0, 3.0])                    # a vector
m = pc.array([ [1, 2], [3, 4] ], dtype="float32")  # a matrix
assert v.shape == (3,) and m.shape == (2, 2)
```

## See also

* [[docs/functions/pycauset.asarray.md|pycauset.asarray]]: the same, under NumPy's asarray name
* [[docs/functions/pycauset.matrix.md|pycauset.matrix]]: a matrix from 2-D data, or a block matrix from a grid
* [[docs/functions/pycauset.vector.md|pycauset.vector]]: a vector from 1-D data
* [[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]]: a NumPy array with the same values
* [[guides/Numpy Integration.md|Numpy Integration]]
