# pycauset.bitwise_and

```python
pycauset.bitwise_and(a, b)    # a & b
```

Element-wise bitwise AND (`a & b`). For matrices and vectors of dtype `bool` or an integer dtype.

Works for every structure and view. The result keeps the structure the operation implies (it
was dense; session 10): `&` is zero where either operand is: a triangle or a diagonal operand makes the result
triangular or diagonal (two causal matrices: the packed bits), and two symmetric operands a
symmetric result. With a scalar `k`, `& k` (and `| 0`, `^ 0`) keeps a
triangle or a diagonal, and any `k` keeps a symmetric matrix symmetric. An antisymmetric operand
gives no symmetry (bitwise operations are not odd), so its results are dense. Values are NumPy's. Shapes broadcast as in NumPy (a
vector is a row). A scalar operand follows NumPy 2: a Python `bool` or `int` takes the integer
operand's dtype and must fit it (`OverflowError` otherwise; with a `bool` operand a Python int
gives `int64`); a NumPy scalar or 0-d array brings its own dtype.

dtype rule (NumPy): `bool` op `bool` is `bool`; integer operands promote as NumPy does
(`int8` op `uint8` is `int16`; `bool` op `int32` is `int32`). Float and complex operands
raise `TypeError`, as in NumPy.

## Parameters

*   **a**, **b** (matrix, vector, NumPy array or scalar; at least one not a scalar): the
    operands, broadcast together.

## Returns

A matrix (or vector) of the result dtype, structured as above.

## Example

```python
import pycauset as pc
import numpy as np

a = pc.matrix(np.array([[1, 2], [3, 4]], dtype=np.int8))
b = pc.matrix(np.array([[3, 3], [3, 3]], dtype=np.int8))
print(pc.bitwise_and(a, b))
```

## See also

[[docs/functions/pycauset.bitwise_or.md|bitwise_or]] · [[docs/functions/pycauset.bitwise_xor.md|bitwise_xor]] · [[docs/functions/pycauset.bitwise_nand.md|bitwise_nand]] · [[docs/functions/pycauset.bitwise_nor.md|bitwise_nor]] · [[docs/functions/pycauset.bitwise_xnor.md|bitwise_xnor]] · [[docs/functions/pycauset.bitwise_not.md|bitwise_not]]
