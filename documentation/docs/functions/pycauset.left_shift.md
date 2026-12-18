---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.left_shift

```python
pycauset.left_shift(x, y)
```

Element-wise x shifted left by y bits (`x << y`); exact: the dtype widens where a value needs it: `np.left_shift` on PyCauset objects.

`np.left_shift(A, B)` calls this too when either operand is a PyCauset object. The operands
broadcast as NumPy's; the result dtype is NumPy's (a Python scalar takes the other operand's
kind; bool with bool gives int8), and an integer result is exact: where a value would wrap in
NumPy (INT_MIN // -1, 1 << 40, 3 ** 50) the dtype widens instead, and `OverflowError` past 64
bits. A triangle, diagonal or symmetric operand keeps its class where the function keeps
zeros (integer division, shifts).

## Parameters

* **x** (*matrix, vector, array-like or scalar*): The first operand; its view is applied.
* **y** (*matrix, vector, array-like or scalar*): The second operand (at least one of the two a matrix or vector).

## Returns

* **matrix or vector**: f of every pair of elements.

## Raises

* **TypeError**: Where NumPy has no loop for the dtypes (complex for the divisions, floats for the shifts; a signed integer with uint64).
* **ValueError**: An integer to a negative integer power, or shapes that do not broadcast.
* **OverflowError**: An exact integer result past 64 bits.
