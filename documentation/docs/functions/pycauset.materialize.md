---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.materialize

```python
pycauset.materialize(a)
```

`a` with its elements stored: a lazy result is computed, a view written out; values never change.

A plain stored matrix is returned as it is. Operations read views and lazy results directly, so
this is only worth calling to trade memory for repeated-access speed (for example before
millions of single-element reads). An array-like is imported as `asarray` does (Python ints
as int64). A triangle's transpose (`T.T`,
`C.T`) is stored as a triangle and stays flagged transposed (`is_lazy` is True; its values are
stored): the class stores only upper triangles.

## Parameters

* **a** (*matrix, vector or array-like*): The object.

## Returns

* **matrix or vector**: Of the same class and dtype, stored.

## Examples

```python
import pycauset as pc

C = pc.causal_matrix(100, seed=1)
D = C - C.T                      # lazy: read from C's bits when needed
print(D.is_lazy)  # True
E = pc.materialize(D)            # the same values, now stored
print(E.is_lazy, (E == D).all())  # False True
```

## See also

* [[docs/functions/pycauset.matmul.md|pycauset.matmul]]: the matrix product
* [[docs/functions/pycauset.save.md|pycauset.save]]: write a .pycauset file
* [[guides/Lazy Evaluation.md|Lazy Evaluation]]
