<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.norm

```python
pycauset.norm(x, ord=None)
```

The norm of a vector or matrix with NumPy's `ord` values, computed in the engine (double precision).

## Parameters

* **x** (*vector, matrix or array-like*): The operand (a 1-D array-like becomes a vector, a 2-D one a dense matrix).
* **ord** (*None, int, float or str*): Matrices: `None` / `'fro'` (Frobenius), `'nuc'` (sum of singular values), `2` / `-2` (largest / smallest singular value), `1` / `-1` (max / min column sum of `|x|`), `inf` / `-inf` (max / min row sum). Vectors: `None` (2-norm), a real `p` (`(sum |x|^p)^(1/p)`), `inf` / `-inf` (max / min `|x|`), `0` (the number of non-zeros).

## Returns

* **float**: The norm.

## Raises

* **ValueError**: An `ord` NumPy does not define for the input; as NumPy, the minimum of nothing (`-2`; `-1` with no columns, `-inf` with no rows) of an empty matrix, and `-inf` of an empty vector (its `inf` norm is 0).

## Examples

```python
import pycauset as pc

v = pc.vector([3.0, 4.0])
assert pc.norm(v) == 5.0 and pc.norm(v, 1) == 7.0
A = pc.matrix([ [3.0, 4.0], [0.0, 0.0] ])
assert pc.norm(A) == 5.0 and pc.norm(A, 1) == 4.0
```

## See also

* [[docs/functions/pycauset.sum.md|pycauset.sum]]: the sum of the elements
