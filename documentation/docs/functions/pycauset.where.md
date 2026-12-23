---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.where

```python
pycauset.where(condition, x=<no value>, y=<no value>)
```

NumPy's `where`: `x` where `condition` is true, else `y`; with one argument, `nonzero(condition)`.

The three operands broadcast as NumPy's (a scalar, a row, a column, a matrix); one pass of
the engine over them, out of core included. `condition` of any dtype counts by its truth
value (nonzero, NaN true). The dtype is NumPy's promotion of `x` and `y` (a Python scalar
takes the other operand's kind; two Python scalars their NumPy dtypes). The class is kept
where it holds for every condition: `where(c, T, 0)` of a triangle or diagonal `T` stays one,
as does `where(C, a, 0)` of a causal matrix `C`; `x` and `y` symmetric under a symmetric
condition give a symmetric result. A causal matrix as the condition with scalar `x` and `y`
picks between two values per bit.

## Parameters

* **condition** (*matrix, vector, array-like or scalar*): Where to take `x` (one argument: the operand of `nonzero`; non-zero counts as True).
* **x** (*matrix, vector, array-like or scalar*): The values where `condition` is true.
* **y** (*matrix, vector, array-like or scalar*): The values where it is false.

## Returns

* **matrix, vector or tuple of DenseVector**: The selected values; with one argument, as `nonzero`.

## Raises

* **ValueError**: Only one of `x` and `y` given, or shapes that do not broadcast.
* **TypeError**: An operand that is not a matrix, vector, array-like or scalar (with one argument, a scalar `condition` too).

## Examples

```python
import pycauset as pc

v = pc.vector([0, 5, 0, 7])
(k,) = pc.where(v > 1)
print(k)  # [1 3]
print(pc.where(v > 1, v, -1))  # [-1  5 -1  7]
```

## See also

* [[docs/functions/pycauset.nonzero.md|pycauset.nonzero]]: the same, for one argument
