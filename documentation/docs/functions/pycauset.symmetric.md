---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.symmetric

```python
pycauset.symmetric(data, *, rtol=None, atol=None)
```

A `SymmetricMatrix` (A = A.T; the upper triangle stored, half the memory) in the input's dtype.

The input is checked in the engine: integers and bool exactly, float and complex element by
element with NumPy's `isclose(rtol, atol, equal_nan=True)` (a nan mirrored by a nan is
symmetric). A complex symmetric matrix is not Hermitian (see `hermitian`).

## Parameters

* **data** (*matrix or array-like*): A square 2-D array (a PyCauset matrix is read in place; Python ints are int32).
* **rtol** (*float or None*): The relative tolerance of the float / complex check (1e-5 when None).
* **atol** (*float or None*): The absolute tolerance (1e-8 when None).

## Returns

* **SymmetricMatrix**: Of the input's dtype.

## Raises

* **ValueError**: Non-square or non-symmetric input (0 x 0 is an empty matrix).
* **TypeError**: A BlockMatrix (convert it explicitly).

## Examples

```python
import pycauset as pc

S = pc.symmetric([ [2, 1], [1, 5] ])
assert type(S).__name__ == "SymmetricMatrix" and S.dtype == "int32"
```

## See also

* [[docs/functions/pycauset.antisymmetric.md|pycauset.antisymmetric]]: A = -A.T
* [[docs/functions/pycauset.hermitian.md|pycauset.hermitian]]: A = A.conj().T
