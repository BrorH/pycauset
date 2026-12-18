---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.where

```python
pycauset.where(condition, x=<no value>, y=<no value>)
```

NumPy's `where`. With one argument, `where(condition)` is `nonzero(condition)`.

The three-argument form (`x` where `condition`, `y` elsewhere) is not implemented yet: it
raises `NotImplementedError` (NumPy's own `where` on PyCauset operands is not called for it).

## Parameters

* **condition** (*matrix, vector or array-like*): The operand; non-zero counts as True.
* **x** (*not supported yet*): The three-argument form's values where `condition` holds.
* **y** (*not supported yet*): Its values elsewhere. Giving one of `x` and `y` without the other is NumPy's `ValueError`.

## Returns

* **tuple of DenseVector**: As `nonzero`.

## Raises

* **ValueError**: Only one of `x` and `y` given.
* **NotImplementedError**: Both `x` and `y` given.

## Examples

```python
import pycauset as pc

v = pc.vector([0, 5, 0, 7])
(k,) = pc.where(v > 1)
print(k)  # [1 3]
```

## See also

* [[docs/functions/pycauset.nonzero.md|pycauset.nonzero]]: the same, for one argument
