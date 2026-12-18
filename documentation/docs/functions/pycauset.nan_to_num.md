---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.nan_to_num

```python
pycauset.nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None)
```

NaN and infinities replaced by numbers: `np.nan_to_num` on PyCauset objects.

NaN becomes `nan`, +inf `posinf` and -inf `neginf` (by default the dtype's largest and
smallest finite values), each part of a complex value on its own, as NumPy's. Integers and
bools are returned as a copy. A triangle or diagonal keeps its class.

## Parameters

* **x** (*matrix, vector or array-like*): The input; its view is applied.
* **copy** (*bool*): Must be True: PyCauset returns a new object (NumPy's in-place form is not supported).
* **nan** (*float*): The value for NaN.
* **posinf** (*float or None*): The value for +inf (None: the dtype's largest finite value).
* **neginf** (*float or None*): The value for -inf (None: the dtype's smallest finite value).

## Returns

* **matrix or vector**: Of x's dtype.

## Raises

* **ValueError**: `copy=False`.
