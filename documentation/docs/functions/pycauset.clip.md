---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.clip

```python
pycauset.clip(a, a_min=None, a_max=None, out=None, *, min=None, max=None)
```

Element-wise values limited to [a_min, a_max]: `np.clip` on PyCauset objects.

`np.clip(M, lo, hi)` and `M.clip(lo, hi)` call this too. NumPy's
`minimum(maximum(a, a_min), a_max)`: a NaN in `a` or a bound gives NaN, a_min above a_max
gives a_max everywhere, None leaves that side open. Scalar bounds take one pass; matrix or
array bounds broadcast (one pass over the three operands). The dtype is NumPy's
(a Python scalar bound takes the matrix's kind); an integer result widens only where a bound
outside the dtype is reached. A triangle or diagonal keeps its class where 0 lies within the
bounds.

## Parameters

* **a** (*matrix, vector or array-like*): The input; its view is applied.
* **a_min** (*scalar, matrix, vector, array-like or None*): The lower bound.
* **a_max** (*scalar, matrix, vector, array-like or None*): The upper bound.
* **out** (*matrix or vector, optional*): The output: the result written into it (its class, dtype and shape exactly; no casting).
* **min** (*scalar, matrix, vector, array-like or None*): NumPy 2's name for `a_min`.
* **max** (*scalar, matrix, vector, array-like or None*): NumPy 2's name for `a_max`.

## Returns

* **matrix or vector**: The clipped values.

## Raises

* **TypeError**: An `out` of another class or dtype than the result.
