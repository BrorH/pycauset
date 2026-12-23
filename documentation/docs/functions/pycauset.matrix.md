---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.matrix

```python
pycauset.matrix(source, dtype=None, *, storage=None, max_in_ram_bytes=None)
```

A matrix from 2-D data, or a block matrix from a grid of matrices.

2-D data gives a `DenseMatrix`; bool data is stored as bits. A 2-D grid whose elements are
all matrices gives a `BlockMatrix` (block rows share a height, block columns a width); in it
`None` or `0` is a zero block of the size its block row and column give, which holds no storage
(an identity scaled by 0, of a neighbouring block's dtype; a bool one is stored bits), a
structural zero as in `block`. Any other grid mixing matrices and
numbers raises. 1-D data raises `TypeError`: a matrix has two
dimensions (`vector` makes a vector, `array` follows the data's dimension as `np.array`
does, and `[ [1, 2, 3] ]` is a 1 x 3 matrix).

## Parameters

* **source** (*sequence, numpy.ndarray or matrix*): Nested lists / tuples, a 2-D NumPy array, a grid of matrices, or a PyCauset matrix (returned as it is).
* **dtype** (*str, type or None*): The element type. Without it a NumPy array keeps its dtype and Python ints are int32 (NumPy: int64; DType System §3.2).
* **storage** (*str or None*): `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
* **max_in_ram_bytes** (*int or None*): An object larger than this goes to a file.

## Returns

* **DenseMatrix or BlockMatrix**: By the input.

## Raises

* **TypeError**: Scalar, 1-D or 3-D input, a vector, a grid mixing matrices and numbers, a grid of NumPy arrays (make each block a PyCauset matrix), an unknown dtype, or `dtype` / placement with a matrix or a block grid as input.
* **ValueError**: Rows of different lengths, or a `storage` other than "ram" / "disk".
* **OverflowError**: A Python int beyond 64 bits (NumPy's message).

## Examples

```python
import pycauset as pc

m = pc.matrix(((1, 2), (3, 4)))                  # int32
f = pc.matrix(((1, 2), (3, 4)), dtype="float32")
A = pc.matrix(((1.0, 0.0), (0.0, 1.0)))
BM = pc.matrix(((A, A), (A, A)))                 # a 4 x 4 BlockMatrix
assert BM.shape == (4, 4)
```

## See also

* [[docs/functions/pycauset.vector.md|pycauset.vector]]: a vector from 1-D data
* [[docs/functions/pycauset.array.md|pycauset.array]]: a vector or matrix, by the data's dimension
* [[docs/functions/pycauset.zeros.md|pycauset.zeros]]: a new matrix or vector of zeros
* [[docs/functions/pycauset.symmetric.md|pycauset.symmetric]]: a SymmetricMatrix (half the storage)
* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: a bit-packed strictly upper triangular matrix
* [[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]]: a NumPy array with the same values
* [[guides/Matrix Guide.md|Matrix Guide]]
