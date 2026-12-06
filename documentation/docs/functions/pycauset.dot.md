<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.dot

```python
pycauset.dot(a, b)
```

NumPy's `dot`: the inner product of two vectors, otherwise the matrix product.

## Parameters

* **a** (*vector, matrix or scalar*): The first operand.
* **b** (*vector, matrix or scalar*): The second operand.

## Returns

* **scalar, vector or matrix**: Two vectors: a scalar (no conjugation): an exact `int` for integers (past 64 bits `OverflowError`; NumPy wraps), `float` or `complex` otherwise. A transposed vector is the `(1, n)` row of `@`: `dot(v, w.T)` is `v @ w.T`, the outer product. A scalar operand: `a * b`, as NumPy. Otherwise `matmul`'s result.

## Raises

* **ValueError**: Sizes that do not match.

## Examples

```python
import pycauset as pc

v = pc.vector([1.0, 2.0, 3.0])
assert pc.dot(v, v) == 14.0
A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
assert pc.dot(A, pc.vector([1.0, 1.0])).shape == (2,)
```

## See also

* [[docs/functions/pycauset.matmul.md|pycauset.matmul]]: the matrix product
* [[docs/functions/pycauset.vecdot.md|pycauset.vecdot]]: the conjugate dot product
