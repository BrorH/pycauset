<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.materialize

```python
pycauset.materialize(a)
```

`a` with its elements stored: a lazy result is computed, a view written out; values never change.

A plain stored matrix is returned as it is. Operations read views and lazy results directly, so
this is only worth calling to trade memory for repeated-access speed (for example before
millions of single-element reads). An array-like is imported.

## Parameters

* **a** (*matrix, vector or array-like*): The object.

## Returns

* **matrix or vector**: Of the same class and dtype, stored.

## Examples

```python
import pycauset as pc

C = pc.causal_matrix(100, seed=1)
D = C - C.T             # lazy: read from C's bits
E = pc.materialize(D)   # the same values, stored
assert not E.is_lazy
```

## See also

* [[guides/Lazy Evaluation.md|Lazy Evaluation]]
