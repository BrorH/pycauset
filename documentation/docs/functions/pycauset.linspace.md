---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.linspace

```python
pycauset.linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None, axis=0)
```

NumPy's `linspace`: `num` evenly spaced values from `start` to `stop`, as a `DenseVector`.

Computed as NumPy does: in the float (or complex) dtype of `start` and `stop` (float64 for
Python numbers), element i is `start + i * step` with `step = (stop - start) / div` (div is
`num - 1` with the endpoint, `num` without), the last element `stop` itself with the endpoint,
then floored and cast for an integer `dtype`.

## Parameters

* **start** (*number*): The first value.
* **stop** (*number*): The last value (or the end, with `endpoint=False`).
* **num** (*int*): How many values (>= 0).
* **endpoint** (*bool*): Whether `stop` is the last value.
* **retstep** (*bool*): Also return the step.
* **dtype** (*str, type or None*): The element type of the result.
* **axis** (*int*): 0 only (the result is a vector).

## Returns

* **DenseVector, or (DenseVector, float) with `retstep`**: The values (and the step).

## Raises

* **ValueError**: A negative `num`, or another `axis`.

## Examples

```python
import pycauset as pc

print(pc.linspace(0, 1, 5))  # [0.   0.25 0.5  0.75 1.  ]
```

## See also

* [[docs/functions/pycauset.arange.md|pycauset.arange]]: values with a given spacing
