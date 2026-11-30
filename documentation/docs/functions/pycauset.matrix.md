<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.matrix

```python
pycauset.matrix(source, dtype=None, *, storage=None, max_in_ram_bytes=None)
```

A matrix from 2-D data (NumPy's `np.array`), or a block matrix from a grid of matrices.

2-D data gives a `DenseMatrix`; 1-D data a vector (as `vector`). Bool data is stored as bits.
A 2-D grid whose elements are all matrices gives a `BlockMatrix` (block rows share a height,
block columns a width); a grid mixing matrices and numbers raises.

## Parameters

* **source** (*sequence, numpy.ndarray or matrix*): Nested lists / tuples, a NumPy array, a grid of matrices, or a PyCauset matrix or vector (returned as it is).
* **dtype** (*str, type or None*): The element type. Without it a NumPy array keeps its dtype and Python ints are int32 (NumPy: int64; DType System §3.2).
* **storage** (*str or None*): `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM unless it is above the memory threshold or does not fit in free RAM.
* **max_in_ram_bytes** (*int or None*): An object larger than this goes to a file.

## Returns

* **DenseMatrix, DenseVector or BlockMatrix**: By the input.

## Raises

* **TypeError**: Scalar or 3-D input, a grid mixing matrices and numbers, an unknown dtype, or `dtype` / placement with a matrix or a block grid as input.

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

* [[docs/functions/pycauset.vector.md|pycauset.vector]]: 1-D data
* [[docs/functions/pycauset.asarray.md|pycauset.asarray]]: NumPy's asarray
* [[docs/functions/pycauset.zeros.md|pycauset.zeros]]: allocate by shape
* [[internals/Block Matrices.md|Block Matrices]]
