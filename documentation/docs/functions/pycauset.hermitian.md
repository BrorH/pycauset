---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.hermitian

```python
pycauset.hermitian(data, *, rtol=None, atol=None)
```

A `HermitianMatrix` (A = A.conj().T; the upper triangle stored) of a complex dtype.

Complex input keeps its dtype; real input becomes the complex dtype of its precision
(float16 / float32: complex_float32, others complex_float64). Checked in the engine within
tolerance (the diagonal must be real). For a real packed type use `symmetric`.

## Parameters

* **data** (*matrix or array-like*): A square 2-D array.
* **rtol** (*float or None*): The relative tolerance of the float / complex check (1e-5 when None).
* **atol** (*float or None*): The absolute tolerance (1e-8 when None).

## Returns

* **HermitianMatrix**: Of the complex dtype.

## Raises

* **ValueError**: Non-square or non-Hermitian input (0 x 0 is an empty matrix).

## Examples

```python
import pycauset as pc

H = pc.hermitian([ [2, 1j], [-1j, 3] ])
assert H.dtype == "complex_float64"
```

## See also

* [[docs/functions/pycauset.symmetric.md|pycauset.symmetric]]: real (or complex) symmetric
