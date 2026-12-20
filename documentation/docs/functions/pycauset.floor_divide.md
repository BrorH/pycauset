---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.floor_divide

```python
pycauset.floor_divide(x, y, out=None)
```

Element-wise the floor of x / y (`x // y`); 0 where an integer y is 0, as NumPy's: `np.floor_divide` on PyCauset objects.

`np.floor_divide(A, B)` calls this too when either operand is a PyCauset object. The operands
broadcast as NumPy's; the result dtype is NumPy's loop for `np.floor_divide` (a Python scalar
takes the other operand's kind; bool with bool counts as int8 where NumPy has no bool loop),
and an integer result is exact: where a value would wrap in NumPy (INT_MIN // -1, 1 << 40,
3 ** 50, gcd(-128, 0)) the dtype widens instead, and `OverflowError` past 64 bits. A
triangle, diagonal or symmetric operand keeps its class where the function keeps zeros
(integer division, shifts, maximum, gcd, hypot, logical_and, ...).

## Parameters

* **x** (*matrix, vector, array-like or scalar*): The first operand; its view is applied.
* **y** (*matrix, vector, array-like or scalar*): The second operand (at least one of the two a matrix or vector).
* **out** (*matrix or vector, optional*): Where the result is written: a PyCauset object of exactly the result's class, dtype and shape (TypeError / ValueError otherwise; no casting). Returned.

## Returns

* **matrix or vector**: f of every pair of elements.

## Raises

* **TypeError**: Where NumPy has no loop for the dtypes (complex for the divisions and the real float functions, floats for the shifts, gcd and lcm and ldexp's exponent).
* **ValueError**: An integer to a negative integer power, or shapes that do not broadcast.
* **OverflowError**: An exact integer result past 64 bits.
