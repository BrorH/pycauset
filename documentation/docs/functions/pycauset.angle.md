---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.angle

```python
pycauset.angle(z, deg=False)
```

The argument of each element, in radians (degrees with `deg`): `np.angle` on PyCauset objects.

`arctan2(imag, real)`: in (-pi, pi]; a real value's is 0, or pi where it is negative (and
-0.0). The dtype is NumPy's: a complex input's real dtype, a real one's float (float16 from
int8 and uint8, float64 from bool). A triangle or diagonal keeps its class.

## Parameters

* **z** (*matrix, vector or array-like*): The input; its view is applied.
* **deg** (*bool*): Degrees instead of radians.

## Returns

* **matrix or vector**: The angles.
