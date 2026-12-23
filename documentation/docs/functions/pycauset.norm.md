---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.norm

```python
pycauset.norm(x, ord=None, axis=None, keepdims=False)
```

The norm of a vector or matrix, or of each row or column, with NumPy's `ord` values, computed in the engine.

Sums are in double precision. The singular-value norms (`2`, `-2`, `'nuc'`) come from the
singular values in the input's precision, as `svdvals`: float32 / complex64 input in single
precision (relative errors ~1e-7 to 1e-6; NumPy computes them in double and rounds).

## Parameters

* **x** (*vector, matrix or array-like*): The operand (a 1-D array-like becomes a vector, a 2-D one a dense matrix).
* **ord** (*None, int, float or str*): Matrices: `None` / `'fro'` / `'f'` (Frobenius), `'nuc'` (sum of singular values), `2` / `-2` (largest / smallest singular value), `1` / `-1` (max / min column sum of `|x|`), `inf` / `-inf` (max / min row sum). Vectors: `None` (2-norm), a real `p` (`(sum |x|^p)^(1/p)`), `inf` / `-inf` (max / min `|x|`), `0` (the number of non-zeros).
* **axis** (*None, int or pair of int*): `None`: the whole vector or matrix. An integer: the vector norm of each column (`0`) or row (`1`, `-1`), one engine pass (a structured class's zeros counted, not read). A pair: the matrix norm, `(1, 0)` that of the transpose.
* **keepdims** (*bool*): With an integer axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

## Returns

* **float or vector**: The norm; with an integer axis a vector of NumPy's dtype (float64 for integers and bool, a real float of the input's precision otherwise), summed in double.

## Raises

* **ValueError**: An `ord` NumPy does not define for the input; as NumPy, the minimum of nothing (`-2`; `-1` with no columns, `-inf` with no rows) of an empty matrix, and `-inf` of an empty vector (its `inf` norm is 0).
* **numpy.linalg.LinAlgError**: `2`, `-2` or `'nuc'` of a matrix with an infinite or nan element ("SVD did not converge"), as `svdvals` (NumPy returns nan for an infinite one).

## Examples

```python
import pycauset as pc

v = pc.vector([3.0, 4.0])
print(pc.norm(v), pc.norm(v, 1), pc.norm(v, float("inf")))  # 5.0 7.0 4.0
A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
# Frobenius
print(pc.norm(A))  # 5.477225575051661
# the largest singular value
print(pc.norm(A, 2))  # 5.464985704219043
# the 1-norm of each column
print(pc.norm(A, 1, axis=0))  # [4. 6.]
```

## See also

* [[docs/functions/pycauset.cond.md|pycauset.cond]]: the condition number
* [[docs/functions/pycauset.svdvals.md|pycauset.svdvals]]: the singular values only
* [[docs/functions/pycauset.vecdot.md|pycauset.vecdot]]: the conjugate dot product of two vectors
* [[docs/functions/pycauset.sum.md|pycauset.sum]]: the sum of all elements, or along an axis
