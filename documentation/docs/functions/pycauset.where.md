---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.where

```python
<<<<<<< HEAD
pycauset.where(condition, x=None, y=None)
```

Elements of `x` where `condition` is true, else of `y`: `np.where(c, x, y)` on PyCauset objects.

The three operands broadcast as NumPy's (a scalar, a row, a column, a matrix); one pass of
the engine over them, out of core included. `condition` of any dtype counts by its truth value
(nonzero, NaN true). The dtype is NumPy's promotion of `x` and `y` (a Python scalar takes the
other operand's kind; two Python scalars their NumPy dtypes). The class is kept where it holds
for every condition: `where(c, T, 0)` of a triangle or diagonal `T` stays one, as does
`where(C, a, 0)` of a causal matrix `C`; `x` and `y` symmetric under a symmetric condition
give a symmetric result. A causal matrix as the condition with scalar `x` and `y` picks
between two values per bit.

## Parameters

* **condition** (*matrix, vector, array-like or scalar*): Where to take `x`.
* **x** (*matrix, vector, array-like or scalar*): The values where `condition` is true.
* **y** (*matrix, vector, array-like or scalar*): The values where it is false.

## Returns

* **matrix or vector**: The selected values.

## Raises

* **TypeError**: Only one of `x` and `y` given, or the one-argument form (`np.nonzero`'s; not yet in PyCauset), or no matrix or vector among the operands.
* **ValueError**: Shapes that do not broadcast.
=======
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
>>>>>>> origin/r2
