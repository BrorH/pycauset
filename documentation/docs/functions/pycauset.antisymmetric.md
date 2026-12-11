---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.antisymmetric

```python
pycauset.antisymmetric(data, *, rtol=None, atol=None)
```

An `AntiSymmetricMatrix` (A = -A.T; the strict upper triangle stored) in the input's dtype.

Signed integer, float and complex dtypes (unsigned and bool cannot be negated). Checked as
`symmetric` does; the diagonal must be zero. An integer element must have a negative in its
dtype: the most negative value (-128 in int8) has none, so it is refused, as an element write
refuses it (NumPy's wrapping `-a` finds `[ [0, -128], [-128, 0] ]` antisymmetric).

## Parameters

* **data** (*matrix or array-like*): A square 2-D array.
* **rtol** (*float or None*): The relative tolerance of the float / complex check (1e-5 when None).
* **atol** (*float or None*): The absolute tolerance (1e-8 when None).

## Returns

* **AntiSymmetricMatrix**: Of the input's dtype.

## Raises

* **ValueError**: Non-square or non-antisymmetric input, a non-zero diagonal, or an unsigned / bool dtype.
* **OverflowError**: An integer input holding its dtype's most negative value off the diagonal.

## Examples

```python
import pycauset as pc

A = pc.antisymmetric([ [0, 2], [-2, 0] ])
print(type(A).__name__)  # AntiSymmetricMatrix
A[0, 1] = 5                      # (1, 0) becomes -5
print(A)
# [ [ 0  5]
#   [-5  0]]
```

## See also

* [[docs/functions/pycauset.symmetric.md|pycauset.symmetric]]: a SymmetricMatrix (half the storage)
* [[docs/functions/pycauset.hermitian.md|pycauset.hermitian]]: a HermitianMatrix
* [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]: the k largest eigenvalues of a skew-symmetric matrix
* [[docs/functions/pycauset.eig_skew.md|pycauset.eig_skew]]: the k largest eigenpairs of a skew-symmetric matrix
* [[guides/Matrix Guide.md|Matrix Guide]]
