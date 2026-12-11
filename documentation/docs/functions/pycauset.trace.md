---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.trace

```python
pycauset.trace(a)
```

The sum of the diagonal of a matrix (NumPy's `trace`).

Computed in the engine for every dtype, structure and view; for a lazy product `A @ B` (dense
float operands and the causal `C @ C`; Lazy Evaluation), from A and B (O(n^2), not the
product). Any other `A @ B` is computed when written (`C @ C.T`, a structured operand), so
`trace(A @ B)` costs the product there.

## Parameters

* **a** (*matrix or array-like*): The matrix (the diagonal runs to min(rows, cols)).

## Returns

* **int, float or complex**: An exact `int` for integer and bool matrices, `float` or `complex` otherwise.

## Examples

```python
import pycauset as pc

print(pc.trace(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])))  # 5.0
# read from the structure, no elements stored
print(pc.trace(pc.identity(1000)))  # 1000.0
```

## See also

* [[docs/functions/pycauset.diagonal.md|pycauset.diagonal]]: the diagonal of a matrix as a vector
* [[docs/functions/pycauset.sum.md|pycauset.sum]]: the sum of all elements, or along an axis
* [[docs/functions/pycauset.det.md|pycauset.det]]: the determinant
