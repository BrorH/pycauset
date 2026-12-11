---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.bitwise_not

```python
pycauset.bitwise_not(a)
```

Element-wise NOT (NumPy's `invert`, the `~` operator): logical for bool, two's complement for integers.

Float and complex operands raise `TypeError`. Every structure and view. The complement of a
symmetric matrix is symmetric; every other result is dense (the zeros of
a triangle become True or -1).

## Parameters

* **a** (*matrix or vector*): Of dtype bool or an integer dtype.

## Returns

* **matrix or vector**: Of `a`'s dtype.

## Raises

* **TypeError**: A float or complex operand.

## Examples

```python
import pycauset as pc

C = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
print(pc.bitwise_not(C))         # ~C: every pair that is not a relation (the diagonal included)
# [ [1 0 0]
#   [1 1 0]
#   [1 1 1]]
# integers: ~x == -x - 1
print(pc.bitwise_not(pc.matrix([ [0, 5] ])))  # [ [-1 -6]]
```

## See also

* [[docs/functions/pycauset.invert.md|pycauset.invert]]: element-wise NOT, NumPy's name
* [[docs/functions/pycauset.bitwise_and.md|pycauset.bitwise_and]]: element-wise AND
* [[docs/functions/pycauset.bitwise_or.md|pycauset.bitwise_or]]: element-wise OR
* [[docs/functions/pycauset.bitwise_xor.md|pycauset.bitwise_xor]]: element-wise XOR
