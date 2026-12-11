---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.determinant

```python
pycauset.determinant(a)
```

The determinant of a square matrix (NumPy's `linalg.det`; `det` and `determinant` are two names for it).

LU in the LAPACK dtype; structured classes use their structure (a triangular matrix multiplies
its diagonal). Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
in complex64, complex128 as is.

## Parameters

* **a** (*matrix or array-like*): Square.

## Returns

* **float or complex**: `complex` for complex matrices, `float` otherwise.

## Raises

* **numpy.linalg.LinAlgError**: Not square.

## Examples

```python
import pycauset as pc

assert abs(pc.determinant(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])) + 2.0) < 1e-12
```

## See also

* [[docs/functions/pycauset.slogdet.md|pycauset.slogdet]]: without overflow
* [[docs/functions/pycauset.trace.md|pycauset.trace]]: the trace
